"""Pydantic models: LLM structured outputs + the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------- Step 2: intake / clarity ----------
class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if not clear.")
    role: str = Field(description="Best-guess normalised job title.")
    location: str = Field(description="Best-guess city/region ('' for country-wide).")
    country_code: str = Field(description="Adzuna country code, lowercase: in, us, gb, au, ca, de, fr, sg ...")
    seniority: Optional[str] = None
    work_mode: Optional[str] = Field(default=None, description="remote / on-site / hybrid / None")
    currency: Optional[str] = Field(default=None, description="ISO code the user wants, if stated.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions you made to fill gaps.")


# ---------- Step 3: plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="3-6 job title variants to search.")
    broader_title_variants: list[str] = Field(default_factory=list, description="2-4 looser titles for retries.")
    where: str = Field(description="Location string for the API ('' = country-wide).")
    country: str = Field(description="Adzuna country code.")
    distance_km: int = 0
    max_days_old: int = 30
    target_postings: int = 150
    title_only: bool = True
    rationale: str = ""


# ---------- Step 4: batch analysis ----------
class PostingFacts(BaseModel):
    id: str
    relevant: bool = Field(description="Is this really a posting for the target role?")
    skills: list[str] = Field(default_factory=list, description="Specific skills/tools/technologies named.")
    seniority: Optional[str] = None


class BatchExtraction(BaseModel):
    items: list[PostingFacts]


# ---------- Step 5: brief ----------
Confidence = Literal["High", "Medium", "Low"]


class InsightDraft(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    statement: str = Field(description="One finding. Use ONLY numbers present in FACTS.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers/confidence are attached by code afterwards."""
    summary: str = Field(description="2-3 sentences.")
    insights: list[InsightDraft] = Field(description="4-6 findings covering demand, compensation, skills.")
    suggested_title: str
    top_skills_to_lead: list[str] = Field(description="5-8 skills chosen from FACTS.skills.")
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line.")


class Insight(BaseModel):
    dimension: str
    statement: str
    postings_behind: int
    confidence: Confidence
    confidence_reason: str


class SalaryBand(BaseModel):
    low: float
    median: float
    high: float
    currency: str
    period: str = "annual"
    based_on_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand]
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill", "Insufficient data"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    postings_fetched: int
    postings_analysed: int
    retries_used: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: dict = Field(description="Deterministic numbers every claim is traced to.")
