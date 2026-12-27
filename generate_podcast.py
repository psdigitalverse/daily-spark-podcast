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
KOKORO_VOICE = "am_michael"  # Male options: 'am_michael', 'am_fenrir', 'bm_george' (set KOKORO_LANG='b')
KOKORO_LANG = "a"            # 'a' = American English, 'b' = British English
KOKORO_SPEED = 1.0

BACKGROUND_MUSIC = "background_music.mp3"
MUSIC_VOLUME = 0.12          # Adjusted background music level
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
-
