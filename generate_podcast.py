import datetime
import json
import os
import subprocess
import numpy as np
import requests
import soundfile as sf
from google import genai
from google.genai import types
from kokoro import KPipeline

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
BUZZSPROUT_API_TOKEN = os.environ["BUZZSPROUT_API_TOKEN"]
BUZZSPROUT_PODCAST_ID = os.environ["BUZZSPROUT_PODCAST_ID"]

GEMINI_MODEL = "gemini-3.5-flash-lite"
KOKORO_VOICE = "am_michael"  # Options: 'af_heart', 'af_bella', 'am_michael', 'am_fenrir', 'bm_george'
KOKORO_LANG = "a"          # 'a' = American English, 'b' = British English
KOKORO_SPEED = 1.0

BACKGROUND_MUSIC = "background_music.mp3"
VOICEOVER_WAV = "voiceover.wav"
OUTPUT_MP3 = "daily_spark_episode.mp3"
TEASER_MP3 = "daily_spark_teaser.mp3"
METADATA_JSON = "episode_metadata.json"

# Rotating weekly pillars & daily angles to prevent topic repetition
PILLARS = [
    ("Resilience & Grit", "Turning setbacks into structured feedback without losing momentum"),
    ("Deep Focus & Attention", "Reclaiming your morning from distraction and dopamine traps"),
    ("Decision Making", "Using inversion and second-order thinking under uncertainty"),
    ("Emotional Mastery", "The Stoic pause between stimulus and response in high-stakes moments"),
    ("Sustainable Ambition", "Avoiding burnout while still shipping meaningful work"),
    ("Habit Architecture", "Designing environments that make good choices automatic"),
    ("Perspective & Clarity", "Letting go of sunk costs and redefining what winning looks like"),
]


def get_daily_theme():
    day_of_year = datetime.datetime.now(datetime.timezone.utc).timetuple().tm_yday
    pillar, angle = PILLARS[day_of_year % len(PILLARS)]
    today_str = datetime.datetime.now(datetime.timezone.utc).strftime("%B %d, %Y")
    return pillar, angle, today_str


def build_podcast_prompt(pillar: str, angle: str, today_date: str) -> str:
    return f"""
You are the head writer and host of "Daily Spark," a top-ranked American daily mindset, behavioral psychology, and high-performance podcast.

Write a complete, word-for-word spoken script for today's episode ({today_date}).
- Theme / Pillar: {pillar}
- Specific Angle: {angle}
- Target Length: 1,500 to 1,700 words (approx. 10 to 12 minutes spoken at a natural pace).
- Target Audience: Ambitious global and US listeners (commuters, professionals, builders, and parents) dealing with real-world pressure, career pivots, burnout, and focus.

STRICT STRUCTURAL REQUIREMENTS:
1. THE 15-SECOND COLD OPEN (No fluff):
   Start immediately in the middle of a sharp, relatable moment, counter-intuitive insight, or tension point.
   NEVER start with "Welcome back to Daily Spark," "Good morning everyone," or "Today we are going to talk about..."
   After the 2-3 sentence hook, add a brief, punchy show intro: "This is Daily Spark."

2. GROUNDED STORYTELLING & PSYCHOLOGY:
   Anchor the episode in ONE concrete, real-world historical anecdote, scientific study, or behavioral psychology framework (e.g., cognitive reframing, inversion, loss aversion, habit stacking, Stoic dichotomy of control). No vague clichés or empty hype.

3. AMERICAN CONVERSATIONAL CADENCE (Optimized for Kokoro-82M TTS):
   - Write strictly for the ear, not the eye. Use natural American English and contractions (you're, don't, it's, we'll, that's).
   - Keep sentences short and punchy (8-18 words on average) so text-to-speech pacing breathes naturally.
   - Vary rhythm: mix crisp 4-word lines for emphasis with smooth explanatory sentences.
   - Spell out awkward abbreviations or symbols as spoken words ("percent" instead of "%", "dollars" instead of "$", "versus" instead of "vs.").

4. CLEAN CHAPTER BREAK (Future Ad Slot):
   Roughly halfway through the script, insert a natural narrative transition followed by a blank line and the exact marker: [AD_BREAK]
   Then continue smoothly into the practical breakdown.

5. THE 5-MINUTE ACTIONABLE TAKEAWAY:
   End with one concrete, specific 5-minute action step the listener can execute today (during their commute, at their desk, or before bed). Close with a calm, memorable one-line sign-off.

FORMATTING RULES:
- Output ONLY the spoken narration script.
- Do NOT include stage directions, sound-effect cues (like [music fades] or [pause]), speaker labels ("HOST:"), markdown bolding, bullet points, or section headings.
- Use single blank lines between paragraphs so the TTS engine inserts natural breathing pauses.
"""


def generate_script_and_metadata(client: genai.Client, pillar: str, angle: str, today_date: str):
    prompt = build_podcast_prompt(pillar, angle, today_date)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    script_text = response.text.strip()
    word_count = len(script_text.split())
    print(f"✅ Generated script: {word_count} words ({pillar})")

    meta_prompt = f"""
Based on this podcast episode script, return a JSON object with:
- "title": Punchy, curiosity-driven Apple Podcasts title (max 65 characters, no episode number)
- "description": 2-3 compelling sentences for Spotify/Apple show notes, ending with one takeaway question
- "teaser_summary": 1-2 short sentences suitable for a 30-second social promo clip

Script excerpt:
{script_text[:2500]}
"""
    meta_response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=meta_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    metadata = json.loads(meta_response.text)
    metadata["date"] = today_date
    metadata["pillar"] = pillar
    metadata["word_count"] = word_count

    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return script_text, metadata


def generate_voiceover(script_text: str, output_wav: str = VOICEOVER_WAV):
    """Generates voiceover on CPU using Kokoro-82M (Apache 2.0) and handles [AD_BREAK]."""
    pipeline = KPipeline(lang_code=KOKORO_LANG)
    audio_chunks = []

    segments = [s.strip() for s in script_text.split("\n\n") if s.strip()]
    for segment in segments:
        if segment == "[AD_BREAK]":
            # 2.0s clean silence for future Dynamic Ad Insertion (DAI)
            audio_chunks.append(np.zeros(int(24000 * 2.0), dtype=np.float32))
            continue

        generator = pipeline(segment, voice=KOKORO_VOICE, speed=KOKORO_SPEED, split_pattern=r"\n+")
        for _, _, audio in generator:
            if audio is not None and len(audio) > 0:
                audio_chunks.append(audio)
                # 0.35s natural pause between paragraphs
                audio_chunks.append(np.zeros(int(24000 * 0.35), dtype=np.float32))

    if not audio_chunks:
        raise RuntimeError("Kokoro failed to generate any audio chunks.")

    full_audio = np.concatenate(audio_chunks)
    sf.write(output_wav, full_audio, 24000)
    duration_sec = len(full_audio) / 24000
    print(f"✅ Saved voiceover to {output_wav} ({duration_sec:.1f}s)")
    return output_wav, duration_sec


def mix_audio_with_ducking(voice_wav: str, music_mp3: str, output_mp3: str):
    """Mixes voiceover with looped background music using FFmpeg sidechain ducking."""
    if not os.path.exists(music_mp3):
        print(f"⚠️ {music_mp3} not found — encoding voiceover only.")
        cmd = [
            "ffmpeg", "-y", "-i", voice_wav,
            "-codec:a", "libmp3lame", "-b:a", "128k",
            output_mp3,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", voice_wav,
            "-stream_loop", "-1", "-i", music_mp3,
            "-filter_complex",
            (
                "[1:a]volume=0.12[music];"
                "[music][0:a]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=400[ducked];"
                "[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2[out]"
            ),
            "-map", "[out]",
            "-codec:a", "libmp3lame", "-b:a", "128k",
            output_mp3,
        ]

    subprocess.run(cmd, check=True)
    print(f"✅ Mixed final episode saved to {output_mp3}")


def create_teaser(input_mp3: str, teaser_mp3: str, duration: int = 30):
    """Extracts a 30-second promo teaser with smooth fade-in and fade-out."""
    fade_out_start = max(0, duration - 2)
    cmd = [
        "ffmpeg", "-y",
        "-i", input_mp3,
        "-t", str(duration),
        "-af", f"afade=t=in:st=0:d=1,afade=t=out:st={fade_out_start}:d=2",
        "-codec:a", "libmp3lame", "-b:a", "128k",
        teaser_mp3,
    ]
    subprocess.run(cmd, check=True)
    print(f"✅ Created {duration}s teaser: {teaser_mp3}")


def upload_to_buzzsprout(mp3_path: str, metadata: dict):
    """Uploads the finished MP3 episode to Buzzsprout."""
    url = f"https://www.buzzsprout.com/api/{BUZZSPROUT_PODCAST_ID}/episodes.json"
    headers = {"Authorization": f"Token token={BUZZSPROUT_API_TOKEN}"}

    data = {
        "title": metadata["title"],
        "description": metadata["description"],
        "private": "false",
    }

    with open(mp3_path, "rb") as audio_file:
        files = {"audio_file": (os.path.basename(mp3_path), audio_file, "audio/mpeg")}
        response = requests.post(url, headers=headers, data=data, files=files, timeout=180)

    if response.status_code not in (200, 201):
        raise RuntimeError(f"Buzzsprout upload failed ({response.status_code}): {response.text}")

    episode_info = response.json()
    print(f"🚀 Uploaded to Buzzsprout! Episode ID: {episode_info.get('id')} — {metadata['title']}")
    return episode_info


def main():
    client = genai.Client(api_key=GEMINI_API_KEY)
    pillar, angle, today_date = get_daily_theme()

    script_text, metadata = generate_script_and_metadata(client, pillar, angle, today_date)
    voice_wav, _ = generate_voiceover(script_text, VOICEOVER_WAV)
    mix_audio_with_ducking(voice_wav, BACKGROUND_MUSIC, OUTPUT_MP3)
    create_teaser(OUTPUT_MP3, TEASER_MP3, duration=30)
    upload_to_buzzsprout(OUTPUT_MP3, metadata)


if __name__ == "__main__":
    main()
