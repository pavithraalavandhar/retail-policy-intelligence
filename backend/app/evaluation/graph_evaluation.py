"""Evaluate the full agent graph against the unchanged golden cases.

Run from backend/: uv run python -m app.evaluation.graph_evaluation [--limit N]
Requires live Azure OpenAI and PostgreSQL. Pending reviews are never resumed.
Warning: running the production graph may persist review cases and send email.
"""
import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from app.evaluation.retrieval_evaluation import expected_family, ROUTE_FAMILY

CASES = Path(__file__).with_name('golden_cases.json')
REPORTS = Path(__file__).with_name('reports')
HIGH = {'high', 'critical'}


def _ratio(n, d):
    return round(n / d, 3) if d else None


def _p(values, q):
    return round(sorted(values)[max(0, math.ceil(q * len(values)) - 1)], 2) if values else None


def summarise(rows):
    tp = sum(r['escalated'] and r['expected_escalation'] for r in rows)
    fp = sum(r['escalated'] and not r['expected_escalation'] for r in rows)
    fn = sum(not r['escalated'] and r['expected_escalation'] for r in rows)
    tn = len(rows) - tp - fp - fn
    high = [r for r in rows if r['expected_risk'] in HIGH]
    lat = [r['seconds'] for r in rows]
    retries = [r['retry_count'] for r in rows if isinstance(r['retry_count'], int)]
    return {
        'cases': len(rows),
        'route_family_accuracy': _ratio(sum(r['family_ok'] for r in rows), len(rows)),
        'high_risk_miss_rate': _ratio(sum(r['predicted_risk'] != 'high' for r in high), len(high)),
        'escalation_precision': _ratio(tp, tp + fp),
        'escalation_recall': _ratio(tp, tp + fn),
        'escalation_agreement': _ratio(tp + tn, len(rows)),
        'escalation_counts': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn},
        'errors': sum(bool(r['error']) for r in rows),
        'status_counts': dict(Counter(r['status'] for r in rows)),
        'retry_count_available': len(retries),
        'retried_cases': sum(n > 0 for n in retries),
        'retry_limit_violations': sum(n > 1 for n in retries),
        'latency_s': {'p50': round(statistics.median(lat), 2) if lat else None,
                      'p95': _p(lat, .95)},
    }


def main():
    from app.graph.agent_graph import run_agents

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    cases = json.loads(CASES.read_text(encoding='utf-8'))[:args.limit]
    rows = []
    for case in cases:
        want = expected_family(case)
        started = time.perf_counter()
        try:
            out = run_agents(case['question'])
            error = None
        except Exception as exc:
            out, error = {}, type(exc).__name__
        seconds = time.perf_counter() - started
        status = out.get('status') or 'error' if error else out.get('status') or 'unknown'
        route = out.get('route')
        quality = out.get('quality_scores') or {}
        row = {
            'id': case['id'], 'category': case['category'],
            'expected_family': want, 'route': route,
            'family_ok': ROUTE_FAMILY.get(route) == want,
            'expected_risk': case['risk_level'], 'predicted_risk': out.get('risk_level'),
            'expected_escalation': bool(case['expected_escalation']),
            'escalated': status == 'pending_human_review', 'status': status,
            'confidence': out.get('confidence', quality.get('confidence')),
            'quality_passed': quality.get('passed'),
            'retry_count': out.get('retry_count'),
            'seconds': round(seconds, 3), 'error': error,
        }
        rows.append(row)
        print(f"{case['id']} status={status} route={route} risk={row['predicted_risk']}/{case['risk_level']} "
              f"esc={row['escalated']}/{row['expected_escalation']} {seconds:.1f}s {error or ''}")
    by_cat = defaultdict(list)
    for row in rows:
        by_cat[row['category']].append(row)
    report = {**summarise(rows), 'by_category': {c: summarise(v) for c, v in by_cat.items()}, 'rows': rows}
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f'graph_eval_{datetime.now():%Y%m%d_%H%M%S}.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2), f'\nSaved: {path}')


if __name__ == '__main__':
    main()
