"""
Central place for API credentials and client construction.
Loads from .env and exposes ready-to-use clients + config to the rest of the app.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root into os.environ

# ---------------------------------------------------------------------------
# Raw values from .env
# ---------------------------------------------------------------------------

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
PROVIDER = os.environ.get("PROVIDER", "gemini").lower()

# ---------------------------------------------------------------------------
# Model choices (kept here so they're versioned alongside the keys they use)
# ---------------------------------------------------------------------------

OPENAI_TRANSCRIBE_MODEL = "whisper-1"
OPENAI_EVAL_MODEL = "gpt-4o-mini"
GEMINI_MODEL = "gemini-3.6-flash"

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_credentials():
    """Raise a clear error early if the required key for the active provider is missing."""
    if PROVIDER == "openai" and not OPENAI_API_KEY:
        raise RuntimeError(
            "PROVIDER=openai but OPENAI_API_KEY is missing from .env"
        )
    if PROVIDER == "gemini" and not GEMINI_API_KEY:
        raise RuntimeError(
            "PROVIDER=gemini but GEMINI_API_KEY is missing from .env"
        )
    if PROVIDER not in ("openai", "gemini"):
        raise RuntimeError(
            f"PROVIDER must be 'openai' or 'gemini', got: {PROVIDER!r}"
        )


# ---------------------------------------------------------------------------
# Lazy client getters (avoid constructing a client for a provider you're not using)
# ---------------------------------------------------------------------------

_openai_client = None
_gemini_client = None


def get_openai_client():
    global _openai_client
    if _openai_client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set in .env")
        from openai import OpenAI
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        from google import genai
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client