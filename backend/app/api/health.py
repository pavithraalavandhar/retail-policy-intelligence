from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Health Check")
def health_check():
    return {"status": "healthy", "service": "Retail Policy Intelligence API"}
