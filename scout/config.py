import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# Always read the project's own .env (not whatever folder you run from); .env wins over stale shell variables.
load_dotenv(ROOT / ".env", override=True)

LLM_MODEL = os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite")
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "google_genai:gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "google_genai:gemini-3.5-flash-lite")

MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "20"))   # below this -> broaden the search
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))                                        # spec: at most two broadening retries
MAX_CLARIFY_ROUNDS = 2                                 # stop asking after 2 rounds, proceed with assumptions
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "40"))        # postings per LLM analysis call
MAX_ANALYSED = int(os.getenv("MAX_ANALYSED", "600"))   # hard cost cap, newest postings kept
MAX_TOOL_ROUNDS = 6                                    # model <-> tool loop guard
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "14"))

# Confidence thresholds (documented in README / write-up)
HIGH_N = 30
MEDIUM_N = 10
LOW_DISCLOSURE = 0.25