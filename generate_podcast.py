import datetime
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Environment Variables (set these in GitHub Actions Secrets)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ELEVENLABS_API_KEY = os.environ["ELEVENLABS_API_KEY"]
ELEVENLABS_VOICE_ID = os.environ["ELEVENLABS_VOICE_ID"]
BUZZSPROUT_API_TOKEN = os.environ["BUZZSPROUT_API_TOKEN"]
BUZZSPROUT_PODCAST_ID = os.environ["BUZZSPROUT_PODCAST_ID"]

BACKGROUND_MUSIC = "background_music.mp3"
VOICE_RAW = "voice_raw.mp3"
FINAL_AUDIO = "final_episode.mp3"
TEASER_AUDIO = "teaser_30s.mp3"
METADATA_FILE = "episode_metadata.json"

# ---------------------------------------------------------------------------
# Calendar-Based Rotating Pillars & Angles (prevents topic repetition)
# ---------------------------------------------------------------------------
PILLARS = [
    "Resilience & Grit",
    "Focus & Deep Work",
    "Emotional Intelligence",
    "Self-Discipline & Habits",
    "Perspective & Gratitude",
    "Courage & Action",
    "Rest, Renewal & Clarity",
]

ANGLES = [
    "a counterintuitive lesson from everyday life",
    "a practical 3-step morning framework",
    "reframing a common fear or setback",
    "a small 2-minute habit that compounds over time",
    "letting go of perfectionism and taking the first step",
]


def generate_episode_script():
    today = datetime.date.today()
    day_of_year = today.timetuple().tm_yday
    pillar = PILLARS[today.weekday()]
    angle = ANGLES[day_of_year % len(ANGLES)]

    prompt = f"""
You are the host of "Daily Spark", a warm, grounded, daily motivational podcast by PS DigitalVerse.
Date: {today.isoformat()}
Theme Pillar: {pillar}
Angle: {angle}

Write a complete 10-to-12-minute solo podcast episode script (~1,300 to 1,600 words) suitable for direct text-to-speech narration (no stage directions, no bracketed cues like [pause] or [music], no markdown symbols).

Return ONLY a valid JSON object with these exact keys:
{{
  "title": "A punchy, memorable episode title (max 65 characters)",
  "description": "A concise 2-3 sentence episode summary for Spotify/Apple Podcasts",
  "script": "The full spoken narration text",
  "teaser_quote": "A powerful 1-2 sentence hook from the episode (around 30 seconds spoken)"
}}
"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.8,
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"Gemini API error {e.code}: {e.read().decode('utf-8')}", file=sys.stderr)
        raise

    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    episode = json.loads(raw_text)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(episode, f, indent=2, ensure_ascii=False)

    print(f"Generated script for: {episode['title']} ({len(episode['script'].split())} words)")
    return episode


def synthesize_speech(text, output_path):
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    payload = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.55,
            "similarity_boost": 0.75,
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            with open(output_path, "wb") as f:
                f.write(resp.read())
    except urllib.error.HTTPError as e:
        print(f"ElevenLabs API error {e.code}: {e.read().decode('utf-8')}", file=sys.stderr)
        raise

    print(f"Synthesized voiceover to {output_path}")


def mix_audio_with_ducking(voice_path, music_path, output_path):
    if not os.path.exists(music_path):
        print(f"Warning: {music_path} not found. Using voiceover without background music.")
        subprocess.run(["cp", voice_path, output_path], check=True)
        return

    # Loop background music to cover full voiceover length, dip volume via sidechaincompress during speech
    filter_complex = (
        "[1:a]volume=0.22[music_quiet];"
        "[music_quiet][0:a]sidechaincompress="
        "threshold=0.03:ratio=6:attack=200:release=800[ducked];"
        "[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2[out]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i", voice_path,
        "-stream_loop", "-1",
        "-i", music_path,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:a", "libmp3lame",
        "-b:a", "128k",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Mixed final audio with sidechain ducking -> {output_path}")


def extract_teaser(input_path, output_path, duration=30):
    # Extract first 30 seconds with gentle fade-in (1s) and fade-out (2s)
    fade_out_start = duration - 2
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-t", str(duration),
        "-af", f"afade=t=in:st=0:d=1,afade=t=out:st={fade_out_start}:d=2",
        "-c:a", "libmp3lame",
        "-b:a", "128k",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Extracted {duration}s teaser -> {output_path}")


def upload_to_buzzsprout(title, description, audio_path):
    url = f"https://www.buzzsprout.com/api/{BUZZSPROUT_PODCAST_ID}/episodes.json"
    cmd = [
        "curl",
        "-sS",
        "-X", "POST",
        "-H", f"Authorization: Token token={BUZZSPROUT_API_TOKEN}",
        "-F", f"title={title}",
        "-F", f"description={description}",
        "-F", "private=false",
        "-F", f"audio_file=@{audio_path}",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("Buzzsprout response:", result.stdout[:500])


def main():
    episode = generate_episode_script()
    synthesize_speech(episode["script"], VOICE_RAW)
    mix_audio_with_ducking(VOICE_RAW, BACKGROUND_MUSIC, FINAL_AUDIO)
    extract_teaser(FINAL_AUDIO, TEASER_AUDIO, duration=30)
    upload_to_buzzsprout(episode["title"], episode["description"], FINAL_AUDIO)
    print("Daily Spark pipeline completed successfully.")


if __name__ == "__main__":
    main()
