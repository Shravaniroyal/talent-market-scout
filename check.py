"""Pre-flight self-test: python check.py
Verifies .env, your Adzuna credentials (1 real API call) and your LLM key (1 tiny call). Run this BEFORE the sample runs."""
from scout import config
from scout.preflight import require_env, soft_warnings


def main():
    require_env()
    print("1/3 .env found and all keys present")
    from scout import tools
    try:
        data = tools._adzuna_network({"results_per_page": 1, "what": "software engineer"}, "us", 1)
        print(f"2/3 Adzuna OK: credentials accepted ({data.get('count', '?')} US postings match). Used 1 real call.")
    except tools.ApiConfigError as e:
        print("2/3 Adzuna FAILED:", e); raise SystemExit(1)
    except Exception as e:
        print(f"2/3 Adzuna FAILED: {e.__class__.__name__}: {e}"); raise SystemExit(1)
    from scout import llm
    try:
        reply = llm._model(config.LLM_MODEL).invoke("Reply with the single word OK.")
        print(f"3/3 LLM OK: {config.LLM_MODEL} answered {str(reply.content).strip()[:20]!r}")
    except Exception as e:
        print(f"3/3 LLM FAILED: {e.__class__.__name__}: {str(e)[:300]}"); raise SystemExit(1)
    print("\nAll good. Now run the samples.")


if __name__ == "__main__":
    main()