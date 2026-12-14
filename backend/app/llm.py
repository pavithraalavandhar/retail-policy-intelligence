"""Shared Azure LLM and embedding clients.

Environment configuration is managed by config.py.

Langfuse observes LLM execution without
controlling business logic or workflow routing.
"""

import logging

from functools import lru_cache

from app.config import get_settings

from app.observability import observation, update, summary


logger = logging.getLogger(__name__)


LLM_TIMEOUT = 60.0
LLM_MAX_RETRIES = 2

EMBEDDING_TIMEOUT = 30.0
EMBEDDING_MAX_RETRIES = 2


# --------------------------------------------------
# 1. Azure LLM client
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_azure_llm():

    from llama_index.llms.azure_openai import AzureOpenAI

    s = get_settings()

    return AzureOpenAI(

        model=s.llm_model,

        deployment_name=s.llm_deployment,

        api_key=s.azure_api_key,

        azure_endpoint=s.azure_endpoint,

        api_version=s.llm_api_version,

        timeout=LLM_TIMEOUT,

        max_retries=LLM_MAX_RETRIES,
    )


# --------------------------------------------------
# 2. Azure embedding client
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_embedding_model():

    from llama_index.embeddings.azure_openai import (
        AzureOpenAIEmbedding,
    )

    s = get_settings()

    return AzureOpenAIEmbedding(

        model="text-embedding-3-small",

        deployment_name=s.embedding_deployment,

        azure_endpoint=s.azure_endpoint,

        api_key=s.azure_api_key,

        api_version=s.azure_api_version,

        timeout=EMBEDDING_TIMEOUT,

        max_retries=EMBEDDING_MAX_RETRIES,
    )


# --------------------------------------------------
# 3. Safe LLM error logging
# --------------------------------------------------

def _log_llm_error(operation, exc):

    logger.error(

        "LLM | operation=%s | "
        "error=%s | code=%s | status=%s",

        operation,

        type(exc).__name__,

        getattr(exc, "code", None),

        getattr(exc, "status_code", None),
    )


def _capture_generation(obs, field, payload):
    """Export only allowlisted, PII-masked telemetry; never raw evidence."""
    if obs is None:
        return
    try:
        if hasattr(payload, "model_dump"):
            payload = payload.model_dump(mode="json")
        protected = summary(payload)
        # Draft.sufficient is not in the shared telemetry allowlist.
        if isinstance(payload, dict) and isinstance(protected, dict):
            if isinstance(payload.get("sufficient"), bool):
                protected["sufficient"] = payload["sufficient"]
        update(obs, **{field: protected})
    except Exception:
        update(obs, **{field: {"status": "Telemetry omitted; protection unavailable"}})


# --------------------------------------------------
# 4. Structured prediction
# --------------------------------------------------

def structured_predict(schema, prompt, **kwargs):

    """Execute structured prediction.

    Langfuse records the operation without
    exporting raw prompts or evidence.
    """

    operation = schema.__name__

    try:

        with observation(

            operation,

            kind="generation",

        ) as obs:

            update(

                obs,

                model=get_settings().llm_model,
            )

            _capture_generation(obs, "input", kwargs)

            result = get_azure_llm().structured_predict(

                schema,

                prompt,

                **kwargs,
            )

            _capture_generation(obs, "output", result)

            return result

    except Exception as exc:

        _log_llm_error(
            operation,
            exc,
        )

        raise


# --------------------------------------------------
# 5. Risk structured prediction
# --------------------------------------------------

def risk_structured_predict(schema, prompt, **kwargs):

    """Reuse the shared structured prediction.

    Azure content filtering remains enabled.
    """

    return structured_predict(

        schema,

        prompt,

        **kwargs,
    )


# --------------------------------------------------
# 6. Text completion
# --------------------------------------------------

def complete(prompt):

    """Execute text completion."""

    try:

        with observation(

            "text_completion",

            kind="generation",

        ) as obs:

            update(

                obs,

                model=get_settings().llm_model,
            )

            result = get_azure_llm().complete(
                prompt
            )

            return result

    except Exception as exc:

        _log_llm_error(
            "complete",
            exc,
        )

        raise