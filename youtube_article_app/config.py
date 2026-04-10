import os
from pathlib import Path

from dotenv import load_dotenv

# Always load .env from the project root (folder that contains streamlit_app.py), not the process cwd.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _clean_secret(value: str) -> str:
    if not value:
        return ""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def reload_env() -> None:
    """Reload .env into os.environ so key edits apply without restarting Python."""
    path = _PROJECT_ROOT / ".env"
    try:
        load_dotenv(path, encoding="utf-8-sig", override=True)
    except TypeError:
        load_dotenv(path, override=True)


def get_groq_credentials() -> tuple[str, str]:
    """Latest GROQ_API_KEY and GROQ_MODEL from .env + environment."""
    reload_env()
    key = _clean_secret(os.environ.get("GROQ_API_KEY", ""))
    model = (os.environ.get("GROQ_MODEL") or "llama-3.3-70b-versatile").strip()
    return key, model


# Initial load for non-Groq settings
reload_env()

LONG_TRANSCRIPT_WORD_THRESHOLD = int(os.environ.get("LONG_TRANSCRIPT_WORD_THRESHOLD", "1000"))
SUMMARY_MW_TRIGGER_TOKENS = int(os.environ.get("SUMMARY_MW_TRIGGER_TOKENS", "1000"))
SUMMARY_MW_KEEP_TOKENS = int(os.environ.get("SUMMARY_MW_KEEP_TOKENS", "200"))
