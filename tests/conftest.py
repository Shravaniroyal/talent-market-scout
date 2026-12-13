"""Make the offline tests independent of whatever is in the developer's .env (quota-saving settings etc.)."""
import pytest

from scout import config


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    for name, value in dict(MIN_POSTINGS=20, MAX_RETRIES=2, BATCH_SIZE=40, MAX_ANALYSED=600,
                            MAX_TOOL_CALLS=14, MAX_TOOL_ROUNDS=6, MAX_CLARIFY_ROUNDS=2).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.delenv("ADZUNA_CALL_BUDGET", raising=False)