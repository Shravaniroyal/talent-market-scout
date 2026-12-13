"""Fail fast with a clear message when keys/.env are wrong, instead of a 60-line traceback."""
import os
import re

from . import config

PROVIDER_KEYS = {
    "google_genai": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY"],
}


def check_env() -> list[str]:
    problems = []
    for var in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        if not os.getenv(var, "").strip():
            problems.append(f"{var} is missing or empty (line must look like {var}=your_value, no quotes).")
    seen = set()
    for model in (config.LLM_MODEL, config.EXTRACT_MODEL, config.FALLBACK_MODEL):
        provider = model.split(":")[0]
        if provider in seen:
            continue
        seen.add(provider)
        keys = PROVIDER_KEYS.get(provider)
        if keys and not any(os.getenv(k, "").strip() for k in keys):
            problems.append(f"Model '{model}' needs {' or '.join(keys)}, but it is missing or empty.")
    if problems and not (config.ROOT / ".env").exists():
        hint = " Found '.env.txt': rename it to '.env' (Notepad adds .txt)." if (config.ROOT / ".env.txt").exists() else ""
        problems.append(f"No .env file in {config.ROOT}.{hint} Copy .env.example to .env and fill it in "
                        "(not needed when the variables are set as hosting secrets).")
    return problems


def soft_warnings() -> list[str]:
    """Credentials that parse but look wrong (placeholders, masked 'xxx', truncated). Printed, not fatal."""
    out = []
    app_id, app_key = os.getenv("ADZUNA_APP_ID", "").strip(), os.getenv("ADZUNA_APP_KEY", "").strip()
    if app_id and not re.fullmatch(r"[0-9a-fA-F]{8}", app_id):
        out.append(f"ADZUNA_APP_ID looks unusual ({len(app_id)} chars, expected 8 letters/digits). Copy it exactly from the dashboard.")
    if app_key and not re.fullmatch(r"[0-9a-fA-F]{32}", app_key):
        out.append(f"ADZUNA_APP_KEY looks unusual ({len(app_key)} chars, expected 32 hex characters). Copy it exactly from the dashboard; "
                   "a masked or placeholder value (xxxx, YOUR_KEY) will be rejected.")
    return out


def require_env() -> None:
    for w in soft_warnings():
        print("Warning:", w)
    problems = check_env()
    if problems:
        print("\nSetup problem(s) found, nothing was called:\n")
        for p in problems:
            print(" -", p)
        print("\nFix .env and run again.")
        raise SystemExit(1)