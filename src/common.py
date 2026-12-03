"""Small helpers shared by the command-line tools and the API clients."""
import os
import sys
from pathlib import Path


def utf8_stdout():
    """Titles contain accents and symbols; make printing them safe on a Windows console."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def env_value(name, env_path=".env"):
    """A setting from the environment, else from a NAME=value line in the git-ignored .env file, else ''."""
    value = os.environ.get(name, "").strip()
    if not value and Path(env_path).exists():
        for line in Path(env_path).read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{name}="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
    return value


def retry_after(response, default=None):
    """Seconds from a Retry-After header, or `default` when it is missing or not a number."""
    headers = {str(k).lower(): v for k, v in (getattr(response, "headers", None) or {}).items()}
    try:
        return float(headers["retry-after"])
    except (KeyError, TypeError, ValueError):
        return default
