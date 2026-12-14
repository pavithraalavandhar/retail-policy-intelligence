"""Backend-owned Auth0 identity endpoint. Never trusts frontend role assertions."""
from fastapi import APIRouter, Depends
from app.security.auth import current_user
router = APIRouter(prefix='/auth', tags=['Authentication'])

@router.get('/me')
def me(user: dict = Depends(current_user)):
    return {'user_id': user['sub'], 'roles': user['roles'], 'authenticated': True}
