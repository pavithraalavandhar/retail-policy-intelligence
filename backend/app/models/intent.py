from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class IntentAnalysis(BaseModel):

    """Structured output from the Intent Agent.

    Responsibilities:
    - Semantic input validation
    - Follow-up context resolution
    - Retrieval planning
    - Preliminary risk classification
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "allowed",
        "out_of_scope",
        "prompt_injection_suspected",
        "harmful_request",
        "unauthorized_or_confidential_request",
        "clarification_required",
        "unsupported_lookup",
    ] = Field(
        description="Semantic input validation result"
    )

    standalone_query: str = Field(
        description=(
            "Original question if already standalone. "
            "Context-resolved question for genuine "
            "follow-ups. Empty for rejected requests."
        )
    )

    route: Literal[
        "rag",
        "sql",
        "hybrid",
    ] | None = Field(
        description=(
            "Evidence sources required to answer "
            "the question. Null for rejected requests."
        )
    )

    document_question: str | None = Field(
        description=(
            "Question for policy document retrieval. "
            "Null when document retrieval is unnecessary."
        )
    )

    sql_question: str | None = Field(
        description=(
            "Question for structured database retrieval. "
            "Null when SQL retrieval is unnecessary."
        )
    )

    reason: str = Field(
        description=(
            "Explanation of input validation, route "
            "selection and preliminary risk."
        )
    )

    preliminary_risk: Literal[
        "low",
        "medium", "high",
    ] | None = Field(
        description=(
            "Initial business compliance risk. "
            "Use low, medium or high based on business consequences. "
            "Null for rejected requests."
        )
    )

    @model_validator(mode="after")
    def validate_intent(self):

        if not self.reason.strip():

            raise ValueError(
                "Classification reason is required"
            )

        # ------------------------------------------
        # 1. Rejected requests
        # ------------------------------------------

        if self.status != "allowed":

            if self.standalone_query.strip():

                raise ValueError(
                    "Rejected requests must have "
                    "an empty standalone_query"
                )

            if any(
                value is not None
                for value in (
                    self.route,
                    self.document_question,
                    self.sql_question,
                    self.preliminary_risk,
                )
            ):

                raise ValueError(
                    "Rejected requests must not "
                    "contain a retrieval plan "
                    "or preliminary risk"
                )

            return self

        # ------------------------------------------
        # 2. Allowed requests
        # ------------------------------------------

        if not self.standalone_query.strip():

            raise ValueError(
                "Allowed requests require "
                "standalone_query"
            )

        if self.route is None:

            raise ValueError(
                "Allowed requests require a route"
            )

        if self.preliminary_risk is None:

            raise ValueError(
                "Allowed requests require "
                "preliminary_risk"
            )

        # ------------------------------------------
        # 3. Validate document retrieval question
        # ------------------------------------------

        if self.route in ("rag", "hybrid"):

            if (
                not self.document_question
                or not self.document_question.strip()
            ):

                raise ValueError(
                    "RAG or Hybrid route requires "
                    "document_question"
                )

        elif self.document_question is not None:

            raise ValueError(
                "SQL route must not contain "
                "document_question"
            )

        # ------------------------------------------
        # 4. Validate SQL retrieval question
        # ------------------------------------------

        if self.route in ("sql", "hybrid"):

            if (
                not self.sql_question
                or not self.sql_question.strip()
            ):

                raise ValueError(
                    "SQL or Hybrid route requires "
                    "sql_question"
                )

        elif self.sql_question is not None:

            raise ValueError(
                "RAG route must not contain "
                "sql_question"
            )

        return self