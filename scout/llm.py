"""Model factory. Structured calls get retry + fallback model for malformed output."""
import warnings

from langchain.chat_models import init_chat_model

# Some Gemini models ignore temperature and warn on every call; harmless noise.
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")

from . import config


def _model(name: str):
    # No temperature: some current models (e.g. claude-sonnet-5-5, gemini-3.x) reject or ignore non-default values.
    return init_chat_model(name, timeout=90, max_retries=2)


def _structured(name: str, schema):
    m = _model(name)
    # Anthropic's newer models do not support forced tool-calling for structured output; use JSON-schema mode there.
    if name.startswith("anthropic:"):
        return m.with_structured_output(schema, method="json_schema")
    return m.with_structured_output(schema)


def get_structured(schema, extract: bool = False):
    """Runnable returning a validated `schema` instance.
    Retry once on validation/parse errors, then fall back to FALLBACK_MODEL."""
    name = config.EXTRACT_MODEL if extract else config.LLM_MODEL
    primary = _structured(name, schema).with_retry(stop_after_attempt=2)
    fallback = _structured(config.FALLBACK_MODEL, schema).with_retry(stop_after_attempt=2)
    return primary.with_fallbacks([fallback])


def get_tool_model(tools):
    """Chat model with the jobs tool bound - the model decides which calls to make."""
    return _model(config.LLM_MODEL).bind_tools(tools)