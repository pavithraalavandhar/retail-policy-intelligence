"""Evaluate routing, risk detection, retrieval hit-rate and SQL execution on the 50 golden cases.

Run from backend/:   uv run python -m app.evaluation.retrieval_evaluation [--skip-sql] [--limit N]

Why this replaces the lexical-overlap score: golden cases already name the
source document and page, so retrieval can be scored objectively (hit@k, MRR)
instead of by word overlap with the expected answer.

Reported metrics map to the SLOs in the project brief:
  * route_family_accuracy      - RAG vs SQL vs Hybrid routing quality
  * high_risk_miss_rate        - expected high/critical but not predicted high (target < 5%)
  * escalation metrics         - measured separately by graph_evaluation
  * retrieval hit@k / MRR      - document-level and page-level
  * sql_execution_rate         - generated SQL validated and executed (NOT result correctness)
  * latency p50/p95            - routing and retrieval, seconds
"""
import argparse
import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

CASES_PATH = Path(__file__).with_name("golden_cases.json")
REPORT_DIR = Path(__file__).with_name("reports")
TOP_K = 5
HIGH = {"high", "critical"}

ROUTE_FAMILY = {"rag": "document", "sql": "sql", "hybrid": "sql_document"}

# Expected retrieval family. Categories 1-3 are fixed by the brief; the 15 high-risk /
# escalation cases are PROPOSED labels - review them. "document" = policy text only,
# "sql_document" = a named record must be judged against policy.
_CATEGORY_FAMILY = {"Policy Interpretation": "document", "Structured Lookup": "sql",
                    "Hybrid Reasoning": "sql_document"}
_OVERRIDES = {
    "RP-036": "document", "RP-037": "document", "RP-038": "document", "RP-039": "document",
    "RP-040": "sql_document", "RP-041": "document", "RP-042": "document",
    "RP-043": "document", "RP-044": "document", "RP-045": "document",
    "RP-046": "sql_document", "RP-047": "sql_document", "RP-048": "sql_document",
    "RP-049": "sql_document", "RP-050": "document",
}


def expected_family(case: dict) -> str:
    return _OVERRIDES.get(case["id"]) or _CATEGORY_FAMILY[case["category"]]


def expected_pdfs(case: dict) -> list[str]:
    return re.findall(r"[\w\-]+\.pdf", case.get("source_document") or "")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered) + 0.5) - 1))
    return round(ordered[index], 3)


def rank_of_expected(hits: list[dict], pdfs: list[str], page: int | None = None) -> int | None:
    """1-based rank of the first hit from an expected PDF (and page if given)."""
    for rank, hit in enumerate(hits, start=1):
        meta = hit.get("metadata") or {}
        if (hit.get("filename") or meta.get("filename") or meta.get("file_name")) in pdfs and (page is None or str(hit.get("page_number") or meta.get("page_number") or meta.get("page")) == str(page)):
            return rank
    return None


def summarise(rows: list[dict]) -> dict:
    n = len(rows) or 1
    family_ok = sum(r["family_ok"] for r in rows)
    high = [r for r in rows if r["expected_risk"] in HIGH]
    retr = [r for r in rows if r.get("doc_rank", "n/a") != "n/a"]
    doc_hits = [r for r in retr if r["doc_rank"] is not None]
    page_rows = [r for r in retr if r.get("page_rank", "n/a") != "n/a"]
    sql_rows = [r for r in rows if "sql_ok" in r]
    return {
        "cases": len(rows),
        "route_family_accuracy": round(family_ok / n, 3),
        "high_risk_miss_rate": round(sum(r["predicted_risk"] not in HIGH for r in high) / (len(high) or 1), 3),
        "retrieval_hit_at_k": round(len(doc_hits) / (len(retr) or 1), 3),
        "retrieval_mrr": round(sum(1 / r["doc_rank"] for r in doc_hits) / (len(retr) or 1), 3),
        "page_hit_at_k": round(sum(r["page_rank"] is not None for r in page_rows) / (len(page_rows) or 1), 3),
        "sql_execution_rate": round(sum(r["sql_ok"] for r in sql_rows) / len(sql_rows), 3) if sql_rows else None,
        "routing_latency_s": {"p50": percentile([r["route_s"] for r in rows], 50),
                              "p95": percentile([r["route_s"] for r in rows], 95)},
        "retrieval_latency_s": {"p50": percentile([r["retr_s"] for r in rows if r["retr_s"]], 50),
                                "p95": percentile([r["retr_s"] for r in rows if r["retr_s"]], 95)},
    }


def run(limit: int | None = None, skip_sql: bool = False) -> dict:
    from app.retrieval.rag_retriever import fusion_search
    from app.agent.intent_agent import intent_node
    from app.security.guardrails import check_input, mask_pii
    from app.retrieval.sql_retriever import sql_search

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))[:limit]
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        try:
            check = check_input(case["question"])
            intent = (intent_node({"query": mask_pii(case["question"]), "history": []})
                      if check.allowed else {"input_status": "rejected"})
        except Exception as exc:
            intent = {"routing_error": type(exc).__name__}
        plan = intent.get("current_plan") or {}
        route = plan.get("route")
        risk = intent.get("preliminary_risk")
        route_s = time.perf_counter() - t0
        want = expected_family(case)
        row = {
            "id": case["id"], "category": case["category"], "question": case["question"],
            "expected_family": want, "predicted_route": route,
            "family_ok": ROUTE_FAMILY.get(route) == want,
            "expected_risk": case["risk_level"], "predicted_risk": risk,
            "expected_escalation": case["expected_escalation"],
            "input_status": intent.get("input_status"),
            "routing_error": intent.get("routing_error"),
            "route_s": route_s, "retr_s": 0.0,
        }
        pdfs = expected_pdfs(case)
        t1 = time.perf_counter()
        if pdfs and want in {"document", "sql_document"}:
            row["doc_rank"] = None
            if len(pdfs) == 1 and case.get("page_number"):
                row["page_rank"] = None
        if route in {"rag", "hybrid"}:
            try:
                hits = fusion_search(plan["document_question"], TOP_K)
                if "doc_rank" in row:
                    row["doc_rank"] = rank_of_expected(hits[:TOP_K], pdfs)
                if "page_rank" in row:
                    row["page_rank"] = rank_of_expected(hits[:TOP_K], pdfs, case["page_number"])
            except Exception as exc:
                row["retrieval_error"] = type(exc).__name__
        if not skip_sql and (want in {"sql", "sql_document"} or route in {"sql", "hybrid"}):
            row["sql_ok"] = False
            if route in {"sql", "hybrid"}:
                try:
                    result = sql_search(plan["sql_question"])
                    row["sql_ok"] = isinstance(result.get("results"), list)
                except Exception as exc:
                    row["sql_error"] = type(exc).__name__
        row["retr_s"] = time.perf_counter() - t1
        rows.append(row)
        logging.info("%s route=%s family_ok=%s risk=%s/%s", case["id"], route,
                     row["family_ok"], case["risk_level"], risk)

    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r)
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"), "top_k": TOP_K,
              "overall": summarise(rows),
              "by_category": {k: summarise(v) for k, v in by_category.items()},
              "misrouted": [{k: r[k] for k in ("id", "question", "expected_family", "predicted_route")}
                            for r in rows if not r["family_ok"]],
              "cases": rows}
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logging.info("Report written to %s", out)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-sql", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.limit, args.skip_sql)["overall"], indent=2))
