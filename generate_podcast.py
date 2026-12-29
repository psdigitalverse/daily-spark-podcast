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


def call_gemini_with_retry(client: genai.Client, contents: str, config=None, max_retries: int
