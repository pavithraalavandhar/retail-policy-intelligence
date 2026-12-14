"""Central application configuration.

Manages:
- PostgreSQL configuration
- Azure OpenAI configuration
- Embedding configuration
- Quality evaluation thresholds

Workflow routing and human review decisions
are handled by the Agent Graph and agents.
"""

import os

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


# --------------------------------------------------
# 1. Load environment configuration
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")


DEFAULT_LLM_API_VERSION = "2025-04-01-preview"


# --------------------------------------------------
# 2. Normalize Azure endpoint
# --------------------------------------------------

def normalise_azure_endpoint(url: str) -> str:

    """Return the Azure resource base endpoint."""

    parsed = urlparse(url.strip())

    if not parsed.scheme or not parsed.netloc:

        return url.strip()

    return f"{parsed.scheme}://{parsed.netloc}/"


if os.getenv("AZURE_OPENAI_ENDPOINT"):

    os.environ["AZURE_OPENAI_ENDPOINT"] = (
        normalise_azure_endpoint(
            os.environ["AZURE_OPENAI_ENDPOINT"]
        )
    )


# --------------------------------------------------
# 3. Required environment variables
# --------------------------------------------------

def _req(name: str) -> str:

    value = os.getenv(name)

    if not value:

        raise ValueError(
            f"{name} is missing from .env"
        )

    return value


# --------------------------------------------------
# 4. Quality thresholds
# --------------------------------------------------

def _threshold(
    name: str,
    default: float,
) -> float:

    value = float(
        os.getenv(name, str(default))
    )

    if not 0.0 <= value <= 1.0:

        raise ValueError(
            f"{name} must be between 0 and 1"
        )

    return value


def relevance_threshold() -> float:

    return _threshold(
        "RELEVANCE_THRESHOLD",
        0.75,
    )


def faithfulness_threshold() -> float:

    return _threshold(
        "FAITHFULNESS_THRESHOLD",
        0.80,
    )


def review_confidence_threshold() -> float:

    """Minimum confidence for quality validation.

    Low confidence does not directly trigger
    human review.
    """

    return _threshold(
        "REVIEW_CONFIDENCE_THRESHOLD",
        0.80,
    )


# --------------------------------------------------
# 5. Application settings
# --------------------------------------------------

@dataclass(frozen=True)
class Settings:

    # PostgreSQL configuration

    db_host: str

    db_port: int

    db_name: str

    db_user: str

    db_password: str

    ingest_user: str

    ingest_password: str

    db_table_name: str

    sql_db_name: str

    # Azure OpenAI configuration

    azure_endpoint: str

    azure_api_key: str

    azure_api_version: str

    llm_api_version: str

    embedding_deployment: str

    llm_deployment: str

    llm_model: str = "gpt-5-mini"

    # Embedding configuration

    embed_dim: int = 1536

    # SQL execution limits

    sql_row_limit: int = 100

    sql_timeout_ms: int = 5000

    @property
    def vector_physical_table(self) -> str:

        """Physical table used by PGVectorStore."""

        return f"data_{self.db_table_name.lower()}"


# --------------------------------------------------
# 6. Initialize application settings
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_settings() -> Settings:

    db_user = _req("DB_USER")

    db_password = _req("DB_PASSWORD")

    db_name = _req("DB_NAME")

    return Settings(

        db_host=os.getenv(
            "DB_HOST",
            "localhost",
        ),

        db_port=int(
            os.getenv("DB_PORT", "5432")
        ),

        db_name=db_name,

        db_user=db_user,

        db_password=db_password,

        ingest_user=(
            os.getenv("DB_INGEST_USER")
            or db_user
        ),

        ingest_password=(
            os.getenv("DB_INGEST_PASSWORD")
            or db_password
        ),

        db_table_name=os.getenv(
            "DB_TABLE_NAME",
            "retail_policy_documents",
        ),

        sql_db_name=(
            os.getenv("SQL_DB_NAME")
            or db_name
        ),

        azure_endpoint=_req(
            "AZURE_OPENAI_ENDPOINT"
        ),

        azure_api_key=_req(
            "AZURE_OPENAI_API_KEY"
        ),

        azure_api_version=_req(
            "AZURE_OPENAI_API_VERSION"
        ),

        llm_api_version=os.getenv(
            "AZURE_OPENAI_LLM_API_VERSION",
            DEFAULT_LLM_API_VERSION,
        ),

        embedding_deployment=_req(
            "AZURE_OPENAI_DEPLOYMENT"
        ),

        llm_deployment=_req(
            "AZURE_OPENAI_LLM_DEPLOYMENT"
        ),

        llm_model=os.getenv(
            "AZURE_OPENAI_LLM_MODEL",
            "gpt-5-mini",
        ),
    )