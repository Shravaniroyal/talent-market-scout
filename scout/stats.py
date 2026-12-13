"""Deterministic numbers. The LLM never computes statistics - every figure traces to real postings."""
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

from . import config

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR", "fr": "EUR",
            "nl": "EUR", "it": "EUR", "es": "EUR", "sg": "SGD", "nz": "NZD", "za": "ZAR", "br": "BRL",
            "pl": "PLN", "mx": "MXN"}
# Midpoints below this look hourly in these markets -> x2080 hours/year
HOURLY_BELOW = {"us": 200, "gb": 150, "ca": 200, "au": 200, "nz": 200}
MIN_ANNUAL = {"in": 50_000}         # implausible-as-annual floor (default 1000)

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence", "dl": "Deep Learning", "deep learning": "Deep Learning",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI", "microsoft power bi": "Power BI",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "sql": "SQL", "mysql": "MySQL", "tableau": "Tableau", "python": "Python", "r": "R",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure", "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "reactjs": "React", "react.js": "React", "react": "React", "nlp": "NLP", "natural language processing": "NLP",
    "pyspark": "Spark", "apache spark": "Spark", "spark": "Spark", "sklearn": "scikit-learn", "scikit-learn": "scikit-learn",
    "tf": "TensorFlow", "tensorflow": "TensorFlow", "pytorch": "PyTorch", "torch": "PyTorch",
    "gen ai": "Generative AI", "genai": "Generative AI", "generative ai": "Generative AI", "llms": "LLMs", "llm": "LLMs",
}


_CO_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|llc|ltd|limited|llp|plc|pvt|private|gmbh|lp)\b")


def norm_employer(name: str) -> str:
    """'Oracle' and 'Oracle Corporation' are one employer; 'VY SYSTEMS PRIVATE LIMITED' == 'Vy Systems'."""
    s = re.sub(r"[^\w\s&]", " ", name.lower())
    s = re.sub(r"\s+", " ", _CO_SUFFIX.sub(" ", s)).strip()
    return s or name.strip().lower()


def canon_skill(raw: str) -> str:
    key = re.sub(r"[^a-z0-9+#. ]", "", raw.lower()).strip()
    key = re.sub(r"\s+", " ", key)
    return ALIASES.get(key, raw.strip())


def title_relevance(title: str, variants: list[str]) -> float:
    toks = set(re.findall(r"[a-z0-9+#]+", title.lower()))
    best = 0.0
    for v in variants:
        vt = set(re.findall(r"[a-z0-9+#]+", v.lower()))
        if vt:
            best = max(best, len(vt & toks) / len(vt))
    return best


def posting_age_days(p: dict, now=None):
    now = now or datetime.now(timezone.utc)
    try:
        return (now - datetime.fromisoformat(p["created"].replace("Z", "+00:00"))).days
    except Exception:
        return None


def annual_salary(p: dict, country: str):
    """Midpoint annual salary or None. Ignores Adzuna's *predicted* salaries (not employer-disclosed)."""
    if str(p.get("salary_is_predicted")) == "1":
        return None, "predicted"
    vals = [v for v in (p.get("salary_min"), p.get("salary_max")) if v]
    if not vals:
        return None, "none"
    mid = sum(vals) / len(vals)
    if mid < HOURLY_BELOW.get(country, 0):
        mid *= 2080
    if mid < MIN_ANNUAL.get(country, 1000):
        return None, "implausible"
    return mid, "ok"


def confidence(n: int, disclosure_rate: float | None = None):
    """High n>=30, Medium n>=10, else Low; compensation is downgraded one level if <25% of postings disclose pay."""
    lvl = 2 if n >= config.HIGH_N else 1 if n >= config.MEDIUM_N else 0
    reason = f"rule: High needs {config.HIGH_N}+ postings, Medium {config.MEDIUM_N}+"
    if disclosure_rate is not None and disclosure_rate < config.LOW_DISCLOSURE and lvl > 0:
        lvl -= 1
        reason += f"; downgraded because only {disclosure_rate:.0%} of postings disclose pay"
    return ["Low", "Medium", "High"][lvl], reason


def _quartiles(vals):
    if len(vals) < 2:
        return (vals[0],) * 3 if vals else (None,) * 3
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return q[0], q[1], q[2]


def compute_stats(postings: list[dict], extractions: list[dict], country: str, requested_currency=None) -> dict:
    by_id = {p["id"]: p for p in postings}
    facts = {}
    for e in extractions:                     # last write wins if an id repeats
        facts[e["id"]] = e
    rel = [by_id[i] for i, f in facts.items() if f.get("relevant") and i in by_id]
    n = len(rel)

    # Demand
    ages = [a for a in (posting_age_days(p) for p in rel) if a is not None]
    employers, raw_names = Counter(), defaultdict(Counter)
    for p in rel:
        nm = p.get("company", "").strip()
        if nm:
            k = norm_employer(nm)
            employers[k] += 1
            raw_names[k][nm] += 1
    label = lambda k: raw_names[k].most_common(1)[0][0]
    top3 = sum(c for _, c in employers.most_common(3))
    demand = {
        "relevant_postings": n,
        "median_age_days": statistics.median(ages) if ages else None,
        "pct_posted_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "top_employers": [{"employer": label(k), "postings": v} for k, v in employers.most_common(8)],
        "top3_employer_share": round(top3 / n, 3) if n else None,
        "distinct_employers": len(employers),
    }

    # Compensation
    sal_pairs, reasons = [], Counter()
    for p in rel:
        v, why = annual_salary(p, country)
        reasons[why] += 1
        if v:
            sal_pairs.append((p["id"], v))
    dropped = 0
    if len(sal_pairs) >= 8:                    # trim extreme outliers (3x IQR)
        q1_, _, q3_ = _quartiles([v for _, v in sal_pairs])
        lo, hi = q1_ - 3 * (q3_ - q1_), q3_ + 3 * (q3_ - q1_)
        kept = [(i, v) for i, v in sal_pairs if lo <= v <= hi]
        dropped, sal_pairs = len(sal_pairs) - len(kept), kept
    sal = [v for _, v in sal_pairs]
    q1, med, q3 = _quartiles(sal)
    cur = CURRENCY.get(country, "local currency")
    comp = {
        "currency": cur, "period": "annual",
        "postings_with_salary": len(sal),
        "disclosure_rate": round(len(sal) / n, 3) if n else 0.0,
        "median": round(med) if med else None, "p25": round(q1) if q1 else None, "p75": round(q3) if q3 else None,
        "excluded": {"predicted_by_adzuna": reasons["predicted"], "implausible": reasons["implausible"], "outliers_trimmed": dropped},
        "currency_note": (f"User asked for {requested_currency}; no FX conversion done, figures are in {cur}."
                          if requested_currency and cur != requested_currency else None),
    }

    # Skills: counted once per posting, variants merged
    counter, skill_ids = Counter(), defaultdict(list)
    for p in rel:
        seen = {canon_skill(s) for s in facts[p["id"]].get("skills", []) if s and s.strip()}
        for s in seen:
            counter[s] += 1
            skill_ids[s].append(p["id"])
    skills = [{"skill": s, "postings": c, "pct": round(c / n, 3)} for s, c in counter.most_common(15)] if n else []

    # Evidence: every statistic above can be traced to these posting ids / links
    evidence = {
        "relevant_ids": [p["id"] for p in rel],
        "salary_ids": [i for i, _ in sal_pairs],
        "skill_ids": {x["skill"]: skill_ids[x["skill"]] for x in skills},
        "sources": {p["id"]: {"title": p["title"], "company": p.get("company", ""), "location": p.get("location", ""),
                              "created": p.get("created", ""), "url": p.get("url", "")} for p in rel},
    }

    return {"demand": demand, "compensation": comp, "skills": skills, "evidence": evidence}