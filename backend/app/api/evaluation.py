"""On-demand quality evaluation of a stored query response (no re-execution)."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from uuid import uuid4
import json
from app.api.deps import valid_uuid
from app.security.auth import require_admin
from app.database.app_store import tx
from app.evaluation.quality import evaluate_quality, evidence_text

router = APIRouter(prefix='/evaluation', tags=['Evaluation'], dependencies=[Depends(require_admin)])

@router.post('/responses/{response_id}', summary='Evaluate stored response')
async def evaluate_response(response_id: str):
    rid = valid_uuid(response_id)
    with tx() as conn:
        row = conn.execute(text('SELECT question, answer, result FROM api_messages WHERE response_id=:id'),
                           {'id': rid}).mappings().first()
    if row is None:
        raise HTTPException(404, 'Response not found')
    result = row['result'] or {}
    stored = result.get('_evaluation_evidence') or {}
    evidence = evidence_text(stored.get('documents') or [], stored.get('sql'))
    # Current response storage usually contains citations but not source excerpts.
    # Never treat citations alone as sufficient grounding.
    quality = await run_in_threadpool(evaluate_quality, row['question'], row['answer'],
                                      evidence, result.get('confidence'))
    with tx() as conn:
        conn.execute(text('INSERT INTO api_evaluations(evaluation_id,response_id,scores) VALUES (:id,:rid,CAST(:scores AS jsonb))'),
                     {'id':str(uuid4()),'rid':rid,'scores':json.dumps(quality)})
    return {'response_id': rid, 'evaluation': quality}

@router.get('/responses/{response_id}', summary='List saved evaluations')
def list_evaluations(response_id: str):
    rid=valid_uuid(response_id)
    with tx() as conn:
        rows=conn.execute(text('SELECT evaluation_id,scores,evaluated_at FROM api_evaluations WHERE response_id=:id ORDER BY evaluated_at DESC'),{'id':rid}).mappings().all()
    return {'response_id':rid,'evaluations':[dict(r) for r in rows]}

