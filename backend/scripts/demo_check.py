"""Pre-demo smoke test. Start the server first, then run:

    uv run python -m scripts.demo_check                      # all checks except upload
    uv run python -m scripts.demo_check path/to/policy.pdf   # also uploads + indexes a PDF

Prints PASS/FAIL per step so you know everything works BEFORE you present.
"""
import sys
import time

import httpx

BASE = "http://127.0.0.1:8000/api"
QUESTIONS = [
    "What data does the Retail Data Protection Policy classify as PII?",
    "And what is the data minimization requirement for it?",   # follow-up: needs session context
]


def step(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        sys.exit(1)


def main():
    c = httpx.Client(base_url=BASE, timeout=180)
    r = c.get("/health")
    step("health", r.status_code == 200)

    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as f:
            r = c.post("/documents/upload", files={"file": (sys.argv[1].split("/")[-1], f, "application/pdf")})
        step("upload", r.status_code in (200, 201), f"-> {r.json().get('status')} chunks={r.json().get('total_chunks')}")
    r = c.get("/documents")
    step("list documents", r.status_code == 200, f"-> {r.json()['total']} documents")

    r = c.post("/sessions")
    step("create session", r.status_code == 201)
    sid = r.json()["session_id"]

    for q in QUESTIONS:
        t = time.time()
        r = c.post("/query", json={"query": q, "session_id": sid})
        step(f"query '{q[:45]}...'", r.status_code == 200, f"({time.time() - t:.1f}s)")
        body = r.json()
        print(f"       status={body['status']} route={body['route']} risk={body['risk_level']} "
              f"confidence={body['confidence']} citations={len(body['citations'])}")
        if body.get("rewritten_query"):
            print(f"       follow-up understood as: {body['rewritten_query']}")
        print(f"       answer: {body['answer'][:160]}...")

    r = c.get(f"/sessions/{sid}/messages")
    step("reload history", r.status_code == 200 and len(r.json()["messages"]) == len(QUESTIONS),
         f"-> {len(r.json()['messages'])} messages")
    r = c.get("/sessions")
    step("list sessions", r.status_code == 200, f"-> {r.json()['total']} sessions")
    print("\nAll checks passed. Demo session id:", sid)


if __name__ == "__main__":
    main()
