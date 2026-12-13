"""Jobs API exposed as a LangChain tool (Adzuna)."""
import hashlib
import json
import os
import pathlib
import time
from typing import Optional

import requests
from langchain_core.tools import tool

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
def _default_cache_dir() -> pathlib.Path:
    import tempfile
    p = pathlib.Path(os.getenv("ADZUNA_CACHE_DIR", ".adzuna_cache"))
    try:
        p.mkdir(exist_ok=True)
        return p
    except OSError:            # read-only working directory (some hosts): use the temp dir
        return pathlib.Path(tempfile.gettempdir()) / "adzuna_cache"


CACHE_DIR = _default_cache_dir()
CACHE_TTL_S = 24 * 3600


def _cache_path(params: dict, country: str, page: int) -> pathlib.Path:
    key = json.dumps({"p": params, "c": country, "pg": page}, sort_keys=True)
    return CACHE_DIR / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")


class ApiConfigError(Exception):
    """Fatal, non-retryable setup problem (bad credentials, local budget used up). Stops the run with a clear message."""


def _calls_file() -> pathlib.Path:
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR / "calls.txt"


def _check_budget() -> None:
    """Refuse a real call once ADZUNA_CALL_BUDGET is reached (protects a small free quota)."""
    f = _calls_file()
    used = int(f.read_text()) if f.exists() else 0
    budget = int(os.getenv("ADZUNA_CALL_BUDGET", "0") or 0)
    if budget and used >= budget:
        raise ApiConfigError(f"Local Adzuna call budget reached ({used}/{budget}). "
                             f"Raise ADZUNA_CALL_BUDGET in .env, or reset .adzuna_cache/calls.txt to your real usage.")


def _record_call() -> None:
    """Count only calls Adzuna actually answered (HTTP 200); failed or rejected requests do not use quota."""
    f = _calls_file()
    f.write_text(str((int(f.read_text()) if f.exists() else 0) + 1))


def _adzuna_request(params: dict, country: str, page: int, attempts: int = 3) -> dict:
    """Cached wrapper: identical searches within 24h cost zero API calls."""
    path = _cache_path(params, country, page)
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_TTL_S:
        return json.loads(path.read_text())
    data = _adzuna_network(params, country, page, attempts)
    CACHE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def _adzuna_network(params: dict, country: str, page: int, attempts: int = 3) -> dict:
    """GET with timeout + exponential backoff on 429/5xx/timeouts. Raises RuntimeError on final failure."""
    params = {**params, "app_id": os.getenv("ADZUNA_APP_ID", ""), "app_key": os.getenv("ADZUNA_APP_KEY", "")}
    if not params["app_id"] or not params["app_key"]:
        raise RuntimeError("ADZUNA_APP_ID / ADZUNA_APP_KEY not set")
    last = "unknown error"
    for i in range(attempts):
        _check_budget()
        try:
            r = requests.get(ADZUNA_URL.format(country=country, page=page), params=params, timeout=15)
            if r.status_code in (401, 403):
                raise ApiConfigError("Adzuna rejected your credentials (HTTP %d). Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env "
                                     "against developer.adzuna.com/admin/access_details (and that your key/plan is still active)." % r.status_code)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
            elif r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:150]}")   # other 4xx: do not retry
            else:
                _record_call()
                return r.json()
        except requests.Timeout:
            last = "timeout"
        except requests.ConnectionError as e:
            last = f"connection error: {e.__class__.__name__}"
        time.sleep(2 ** i)
    raise RuntimeError(f"Adzuna failed after {attempts} attempts ({last})")


def _slim(job: dict) -> dict:
    return {
        "id": str(job.get("id")),
        "title": job.get("title", ""),
        "company": (job.get("company") or {}).get("display_name", ""),
        "location": (job.get("location") or {}).get("display_name", ""),
        "description": job.get("description", ""),
        "created": job.get("created", ""),
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        "salary_is_predicted": str(job.get("salary_is_predicted", "0")),
        "contract_time": job.get("contract_time"),
        "url": job.get("redirect_url", ""),
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    country: str,
    where: str = "",
    page: int = 1,
    max_days_old: int = 30,
    distance_km: int = 0,
    title_only: bool = True,
) -> tuple[str, dict]:
    """Search live job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. "Data Analyst".
        country: Adzuna country code (in, us, gb, au, ca, de, fr, sg ...).
        where: city / region; empty string searches the whole country.
        page: result page, starting at 1 (50 postings per page).
        max_days_old: only postings newer than this many days.
        distance_km: search radius around `where` (0 = API default).
        title_only: match keywords in the title only (more precise).
    """
    what, where, country = what.strip().lower(), where.strip().lower(), country.strip().lower()  # stable cache keys
    params = {"results_per_page": 50, "what": what, "max_days_old": max_days_old, "sort_by": "date"}
    if where:
        params["where"] = where
    if distance_km:
        params["distance"] = distance_km
    if title_only:
        params["title_only"] = what
        params.pop("what")
    try:
        data = _adzuna_request(params, country, page)
    except RuntimeError as e:
        # Never raise into the graph: tell the model, and record the error in the artifact.
        return f"ERROR: {e}", {"postings": [], "total": 0, "error": str(e)}
    jobs = [_slim(j) for j in data.get("results", [])]
    total = data.get("count", len(jobs))
    sample = "; ".join(j["title"] for j in jobs[:3])
    content = (f"Fetched {len(jobs)} postings (page {page}) for '{what}' in '{where or country}'. "
               f"{total} total match. Examples: {sample}")
    return content, {"postings": jobs, "total": total, "error": None}