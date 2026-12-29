import datetime
import email.utils
import json
import os
import subprocess
import time
import xml.sax.saxutils as saxutils
import numpy as np
import soundfile as sf
from google import genai
from google.genai import types
from kokoro import KPipeline

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

SITE_BASE_URL = "https://psdigitalverse.github.io/daily-spark-podcast"
PODCAST_TITLE = "Daily Spark"
PODCAST_AUTHOR = "Daily Spark"
PODCAST_EMAIL = "psdigitalverse@gmail.com"
PODCAST_DESCRIPTION = (
    "Daily behavioral science, mindset, and high-performance strategies for "
    "ambitious minds. Think sharper. Act bolder. Every morning. "
    "Disclosure: This podcast uses AI-generated narration and scripting tools "
    "to produce daily episodes."
)

GEMINI_MODEL = "gemini-3.5-flash-lite"
KOKORO_VOICE = "am_michael"
KOKORO_LANG = "a"
KOKORO_SPEED = 1.0

BACKGROUND_MUSIC = "background_music.mp3"
MUSIC_VOLUME = 0.12
VOICEOVER_WAV = "voiceover.wav"
TEASER_MP3 = "daily_spark_teaser.mp3"

DOCS_DIR = "docs"
EPISODES_DIR = os.path.join(DOCS_DIR, "episodes")
EPISODES_JSON = os.path.join(DOCS_DIR, "episodes.json")
RSS_XML = os.path.join(DOCS_DIR, "rss.xml")
COVER_URL = f"{SITE_BASE_URL}/cover.jpg"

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
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    pillar, angle = PILLARS[now_utc.timetuple().tm_yday % len(PILLARS)]
    return pillar, angle, now_utc.strftime("%B %d, %Y"), now_utc.strftime("%Y-%m-%d"), now_utc


def call_gemini_with_retry(client: genai.Client, contents: str, config=None, max_retries: int = 4):
    """Retries temporary 503/429 spikes with backoff and falls back if needed."""
    models_to_try = [GEMINI_MODEL, "gemini-2.5-flash"]
    delays = [10, 20, 40, 60]

    for model_name in models_to_try:
        for attempt in range(max_retries):
            try:
                kwargs = {"model": model_name, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                return client.models.generate_content(**kwargs)
            except Exception as e:
                err_str = str(e)
                if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                    wait = delays[min(attempt, len(delays) - 1)]
                    print(f"⚠️ {model_name} busy ({err_str[:60]}...). Retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    raise e
        print(f"🔄 Switching fallback model after {max_retries} attempts on {model_name}...")

    raise RuntimeError("All Gemini models remained unavailable after retries.")


def build_podcast_prompt(pillar: str, angle: str, today_date: str) -> str:
    return f"""
You are the head writer and host of "Daily Spark," a top-ranked American daily mindset, behavioral psychology, and high-performance podcast.

Write a complete, word-for-word spoken script for today's episode ({today_date}).
- Theme / Pillar: {pillar}
- Specific Angle: {angle}
- Target Length: 3,400 to 3,700 words (approx. 24 to 26 minutes spoken at a natural pace). Do NOT rush or summarize—develop the story, psychology, and practical examples thoroughly.
- Target Audience: Ambitious US and global listeners (commuters, professionals, builders, and parents) dealing with real-world pressure, career pivots, burnout, and focus.

STRICT 4-ACT STRUCTURAL REQUIREMENTS:
1. ACT 1 — THE COLD OPEN & MODERN TENSION (approx. 400–500 words):
   Start immediately in the middle of a sharp, relatable moment, counter-intuitive insight, or high-stakes scenario.
   NEVER start with "Welcome back to Daily Spark," "Good morning everyone," or "Today we are going to talk about..."
   After the 2–3 sentence hook, add this exact brief show intro and AI disclosure: "This is Daily Spark. Note: today's episode is produced using AI-generated scripting and narration."
   Then unpack why this modern problem (burnout, distraction, hesitation, or plateauing) hits ambitious people so hard today.

2. ACT 2 — THE REAL-WORLD STORY / CASE STUDY (approx. 1,000–1,100 words):
   Anchor the episode in ONE detailed, real-world historical anecdote, scientific study, or notable case study with concrete names, setting, tension, and stakes.
   Build narrative momentum before revealing how the situation resolved.

   At the end of Act 2 (roughly the 8-minute mark), write a smooth narrative transition followed by a blank line and the exact marker: [AD_BREAK]

3. ACT 3 — THE BEHAVIORAL SCIENCE FRAMEWORK (approx. 1,100–1,200 words):
   Break down the psychology or mental model behind why the story unfolded that way (e.g., cognitive reframing, inversion, loss aversion, habit stacking, Stoic dichotomy of control).
   Organize this into 3 concrete, memorable lessons—illustrating each with an everyday workplace, relationship, or personal-finance example so there is zero fluff.

   At the end of Act 3 (roughly the 16-minute mark), write a smooth narrative transition followed by a blank line and the exact marker: [AD_BREAK]

4. ACT 4 — PRACTICAL APPLICATION & 5-MINUTE CHALLENGE (approx. 800–900 words):
   Walk the listener step-by-step through how to apply this framework today—on their commute, at their desk, or before bed.
   Anticipate the #1 obstacle or excuse that trips people up and show how to counter it.
   End with one specific 5-minute action challenge for today and a calm, memorable one-line sign-off.

AMERICAN CONVERSATIONAL CADENCE (Optimized for Kokoro-82M TTS):
- Write strictly for the ear, not the eye. Use natural American English and contractions (you're, don't, it's, we'll, that's).
- Keep sentences short and punchy (8–18 words on average) so text-to-speech pacing breathes naturally.
- Vary rhythm: mix crisp 4-word lines for emphasis with smooth explanatory sentences.
- Spell out awkward abbreviations or symbols as spoken words ("percent" instead of "%", "dollars" instead of "$", "versus" instead of "vs.").

FORMATTING RULES:
- Output ONLY the spoken narration script.
- Do NOT include stage directions, sound-effect cues (like [music fades] or [pause]), speaker labels ("HOST:"), markdown bolding, bullet points, or section headings.
- Use single blank lines between paragraphs so the TTS engine inserts natural breathing pauses.
"""


def generate_script_and_metadata(client: genai.Client, pillar: str, angle: str, today_date: str):
    response = call_gemini_with_retry(
        client,
        build_podcast_prompt(pillar, angle, today_date),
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
    meta_response = call_gemini_with_retry(
        client,
        meta_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    metadata = json.loads(meta_response.text)
    metadata["description"] += "\n\nDisclosure: This episode features AI-generated narration and scripting."
    metadata["date"] = today_date
    metadata["pillar"] = pillar
    metadata["word_count"] = word_count
    return script_text, metadata


def generate_voiceover(script_text: str, output_wav: str = VOICEOVER_WAV):
    pipeline = KPipeline(lang_code=KOKORO_LANG)
    audio_chunks = []

    for segment in [s.strip() for s in script_text.split("\n\n") if s.strip()]:
        if segment == "[AD_BREAK]":
            audio_chunks.append(np.zeros(int(24000 * 2.0), dtype=np.float32))
            continue
        for _, _, audio in pipeline(segment, voice=KOKORO_VOICE, speed=KOKORO_SPEED, split_pattern=r"\n+"):
            if audio is not None and len(audio) > 0:
                audio_chunks.append(audio)
                audio_chunks.append(np.zeros(int(24000 * 0.35), dtype=np.float32))

    if not audio_chunks:
        raise RuntimeError("Kokoro failed to generate any audio chunks.")

    full_audio = np.concatenate(audio_chunks)
    sf.write(output_wav, full_audio, 24000)
    duration_sec = int(len(full_audio) / 24000)
    print(f"✅ Saved voiceover ({duration_sec}s / {duration_sec / 60:.1f} min)")
    return output_wav, duration_sec


def mix_audio_with_ducking(voice_wav: str, music_mp3: str, output_mp3: str):
    if not os.path.exists(music_mp3):
        cmd = ["ffmpeg", "-y", "-i", voice_wav, "-codec:a", "libmp3lame", "-b:a", "96k", output_mp3]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", voice_wav,
            "-stream_loop", "-1", "-i", music_mp3,
            "-filter_complex",
            (
                f"[1:a]volume={MUSIC_VOLUME}[music];"
                "[music][0:a]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=400[ducked];"
                "[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2[out]"
            ),
            "-map", "[out]",
            "-codec:a", "libmp3lame", "-b:a", "96k",
            output_mp3,
        ]
    subprocess.run(cmd, check=True)
    print(f"✅ Mixed final episode: {output_mp3} (music volume={MUSIC_VOLUME})")


def create_teaser(input_mp3: str, teaser_mp3: str, duration: int = 30):
    fade_out_start = max(0, duration - 2)
    cmd = [
        "ffmpeg", "-y", "-i", input_mp3, "-t", str(duration),
        "-af", f"afade=t=in:st=0:d=1,afade=t=out:st={fade_out_start}:d=2",
        "-codec:a", "libmp3lame", "-b:a", "96k", teaser_mp3,
    ]
    subprocess.run(cmd, check=True)


def update_rss_feed(metadata: dict, filename: str, file_size: int, duration_sec: int, now_utc: datetime.datetime):
    os.makedirs(DOCS_DIR, exist_ok=True)
    episodes = []
    if os.path.exists(EPISODES_JSON):
        with open(EPISODES_JSON, "r", encoding="utf-8") as f:
            episodes = json.load(f)

    # Remove duplicate entry for the same filename if re-running same day
    episodes = [e for e in episodes if e["filename"] != filename]
    episodes.insert(0, {
        "guid": f"{SITE_BASE_URL}/episodes/{filename}",
        "filename": filename,
        "title": metadata["title"],
        "description": metadata["description"],
        "pub_date": email.utils.format_datetime(now_utc),
        "file_size": file_size,
        "duration_sec": duration_sec,
    })

    with open(EPISODES_JSON, "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=2)

    items_xml = []
    for ep in episodes:
        t = saxutils.escape(ep["title"])
        d = saxutils.escape(ep["description"])
        url = f"{SITE_BASE_URL}/episodes/{ep['filename']}"
        items_xml.append(f"""    <item>
      <title>{t}</title>
      <description>{d}</description>
      <itunes:summary>{d}</itunes:summary>
      <enclosure url="{url}" length="{ep['file_size']}" type="audio/mpeg" />
      <guid isPermaLink="false">{ep['guid']}</guid>
      <pubDate>{ep['pub_date']}</pubDate>
      <itunes:duration>{ep['duration_sec']}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
    </item>""")

    rss = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>{saxutils.escape(PODCAST_TITLE)}</title>
    <link>{SITE_BASE_URL}</link>
    <language>en-us</language>
    <description>{saxutils.escape(PODCAST_DESCRIPTION)}</description>
    <itunes:author>{saxutils.escape(PODCAST_AUTHOR)}</itunes:author>
    <itunes:summary>{saxutils.escape(PODCAST_DESCRIPTION)}</itunes:summary>
    <itunes:owner>
      <itunes:name>{saxutils.escape(PODCAST_AUTHOR)}</itunes:name>
      <itunes:email>{PODCAST_EMAIL}</itunes:email>
    </itunes:owner>
    <itunes:image href="{COVER_URL}" />
    <itunes:category text="Health &amp; Fitness">
      <itunes:category text="Mental Health" />
    </itunes:category>
    <itunes:explicit>false</itunes:explicit>
{chr(10).join(items_xml)}
  </channel>
</rss>
"""
    with open(RSS_XML, "w", encoding="utf-8") as f:
        f.write(rss)
    print(f"🚀 Updated RSS feed: {RSS_XML} ({len(episodes)} episodes total)")


def main():
    os.makedirs(EPISODES_DIR, exist_ok=True)
    client = genai.Client(api_key=GEMINI_API_KEY)
    pillar, angle, today_date, date_slug, now_utc = get_daily_theme()

    filename = f"daily_spark_{date_slug}.mp3"
    output_mp3 = os.path.join(EPISODES_DIR, filename)

    script_text, metadata = generate_script_and_metadata(client, pillar, angle, today_date)
    voice_wav, duration_sec = generate_voiceover(script_text, VOICEOVER_WAV)
    mix_audio_with_ducking(voice_wav, BACKGROUND_MUSIC, output_mp3)
    create_teaser(output_mp3, TEASER_MP3, duration=30)

    file_size = os.path.getsize(output_mp3)
    update_rss_feed(metadata, filename, file_size, duration_sec, now_utc)


if __name__ == "__main__":
    main()
