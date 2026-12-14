from fastapi import APIRouter

from app.api import auth, documents, health, query, sessions, reviews

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(documents.router)
api_router.include_router(query.router)
api_router.include_router(sessions.router)
api_router.include_router(reviews.router)
