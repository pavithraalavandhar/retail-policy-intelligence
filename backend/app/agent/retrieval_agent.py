"""ACT: Retrieve evidence, generate a grounded answer
and obtain independent quality evaluation results.

Workflow routing is handled by the Agent Graph.
Compliance and risk decisions are handled by
their respective agents.
"""

import logging

from app.graph.state import AgentState
from app.graph.sanitize import sanitize

from app.retrieval.rag_retriever import fusion_search
from app.retrieval.sql_retriever import sql_search
from app.retrieval.hybrid_retriever import hybrid_search
from app.retrieval.evidence_answer import assess_and_draft


logger = logging.getLogger(__name__)


def retrieval_node(state: AgentState) -> dict:

    plan = state.get("current_plan") or {}

    route = plan.get("route")

    top_k = state.get("top_k", 5)

    retry_count = state.get("retry_count", 0)

    logger.info(
        "ACT | route=%s | retry=%s | top_k=%s",
        route,
        retry_count,
        top_k,
    )

    result = {
        "documents": [],
        "sql": None,
        "retrieval_error": None,
        "sql_error": None,
    }

    # -----------------------------------------
    # 1. Retrieve evidence
    # -----------------------------------------

    try:

        if route == "rag":

            result["documents"] = fusion_search(
                plan["document_question"],
                top_k,
            )

        elif route == "sql":

            result["sql"] = sql_search(
                plan["sql_question"]
            )

        elif route == "hybrid":

            hybrid_result = hybrid_search(
                plan["document_question"],
                plan["sql_question"],
                top_k,
            )

            for key in result:

                if key in hybrid_result:

                    result[key] = hybrid_result[key]

        else:

            raise ValueError("InvalidRetrievalRoute")

    except Exception as exc:

        error_key = (
            "sql_error"
            if route == "sql"
            else "retrieval_error"
        )

        error_type = type(exc).__name__

        if exc.__cause__ is not None:

            error_type += (
                ":" + type(exc.__cause__).__name__
            )

        result[error_key] = error_type

        logger.error(
            "ACT | route=%s | error=%s",
            route,
            error_type,
        )

    # -----------------------------------------
    # 2. Validate document retrieval results
    # -----------------------------------------

    if result["documents"] is None:

        result["documents"] = []

    if not isinstance(result["documents"], list):

        result["documents"] = []

        result["retrieval_error"] = (
            result["retrieval_error"]
            or "InvalidDocumentResult"
        )

    if (
        route in ("rag", "hybrid")
        and not result["documents"]
        and not result["retrieval_error"]
    ):

        result["retrieval_error"] = "NoPolicyEvidence"

    # -----------------------------------------
    # 3. Validate SQL retrieval results
    # -----------------------------------------

    if route in ("sql", "hybrid"):

        if result["sql"] is None:

            result["sql_error"] = (
                result["sql_error"]
                or "NoSQLResult"
            )

        elif not isinstance(result["sql"], dict):

            result["sql"] = None

            result["sql_error"] = (
                result["sql_error"]
                or "InvalidSQLResult"
            )

    if route in ("sql", "hybrid") and isinstance(result["sql"], dict):
        if not isinstance(result["sql"].get("results"), list):
            result["sql_error"] = result["sql_error"] or "InvalidSQLRows"

    # Sanitize retrieved evidence before further use.

    result = sanitize(result)

    # Collect retrieval errors.

    errors = [

        {
            "node": "retrieval",
            "source": source,
            "error": result[key],
        }

        for source, key in (
            ("rag", "retrieval_error"),
            ("sql", "sql_error"),
        )

        if result[key]
    ]

    logger.info(
        "ACT | documents=%s | sql_rows=%s | errors=%s",
        len(result["documents"]),
        (result["sql"] or {}).get("row_count"),
        len(errors),
    )

    # -----------------------------------------
    # 4. Initialize current attempt state
    # -----------------------------------------

    update = {

        **result,

        "route": route,

        "effective_retrieval_route": route,

        "candidate_document_count": len(
            result["documents"]
        ),

        "node_errors": errors,

        "draft_answer": "",

        "evidence_sufficient": False,

        "assessment_error": None,

        "quality_scores": {
            "passed": False,
        },

        "quality_review_reasons": [],
    }

    # -----------------------------------------
    # 5. Handle incomplete retrieval
    # -----------------------------------------

    if errors:

        update["quality_review_reasons"] = [

            f"{error['source']}: {error['error']}"

            for error in errors
        ]

        for error in errors:

            logger.warning(
                "ACT | source=%s | error=%s",
                error["source"],
                error["error"],
            )

        logger.warning(
            "ACT | retrieval incomplete; "
            "grounded answer generation skipped"
        )

        return update

    # -----------------------------------------
    # 6. Grounded answer and quality evaluation
    # -----------------------------------------

    try:

        logger.info(
            "ACT | grounded answer and "
            "quality evaluation started"
        )

        current_state = {
            **state,
            **update,
        }

        # assess_and_draft performs:
        #
        # 1. Evidence preparation
        # 2. Grounded answer generation (LLM)
        # 3. Independent quality evaluation (LLM)
        # 4. Threshold comparison (Python)
        # 5. Final evidence quality decision
        #
        # Called only once per retrieval attempt.

        evaluation = assess_and_draft(
            current_state,
            result,
        )

        # Accept only retrieval evaluation fields.

        allowed_fields = (

            "draft_answer",

            "evidence_sufficient",

            "quality_scores",

            "quality_review_reasons",
        )

        update.update({

            key: evaluation[key]

            for key in allowed_fields
        })

    except Exception as exc:

        error_type = type(exc).__name__

        logger.error(
            "ACT | evidence evaluation failed: %s",
            error_type,
        )

        update.update({

            "assessment_error": error_type,

            "evidence_sufficient": False,

            "draft_answer": "",

            "quality_scores": {
                "passed": False,
            },

            "quality_review_reasons": [
                f"Evidence evaluation failed: {error_type}"
            ],
        })

        update["node_errors"].append({

            "node": "retrieval",

            "source": "evidence_answer",

            "error": error_type,
        })

        return update

    # -----------------------------------------
    # 7. Log quality evaluation results
    # -----------------------------------------

    quality = update["quality_scores"]

    logger.info(
        "QUALITY | relevance=%s | "
        "faithfulness=%s | confidence=%s | passed=%s",
        quality.get("relevance"),
        quality.get("faithfulness"),
        quality.get("confidence"),
        quality.get("passed"),
    )

    logger.info(
        "ACT | completed | route=%s | retry=%s | "
        "evidence_sufficient=%s | quality_passed=%s",
        route,
        retry_count,
        update["evidence_sufficient"],
        quality.get("passed"),
    )

    # -----------------------------------------
    # 8. Return results to the Agent Graph
    # -----------------------------------------

    return update