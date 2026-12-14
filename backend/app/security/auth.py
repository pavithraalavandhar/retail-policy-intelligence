"""Auth0/OIDC JWT verification; fails closed without configuration."""

import os
import logging

from functools import lru_cache

from fastapi import Depends, HTTPException
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)


logger = logging.getLogger(__name__)

bearer = HTTPBearer(auto_error=False)


REVIEWER_ROLES = {
    "admin",
    "reviewer",
    "compliance",
    "legal",
    "vendor_risk",
    "security",
    "ethics",
}


def _issuer() -> str:

    value = (
        os.getenv("JWT_ISSUER")
        or os.getenv("AUTH0_DOMAIN", "")
    )

    value = value.strip().rstrip("/")

    if value and not value.startswith(
        ("https://", "http://")
    ):
        value = "https://" + value

    return value


@lru_cache(maxsize=1)
def _jwks():

    import jwt

    issuer = _issuer()

    if not issuer.startswith("https://"):
        raise RuntimeError(
            "Configure HTTPS JWT_ISSUER"
        )

    return jwt.PyJWKClient(
        issuer + "/.well-known/jwks.json",
        cache_jwk_set=True,
        lifespan=3600,
    )


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict:

    import jwt

    issuer = _issuer()

    audience = (
        os.getenv("JWT_AUDIENCE")
        or os.getenv("AUTH0_AUDIENCE")
        or os.getenv("API_AUDIENCE")
    )

    if not credentials or not issuer or not audience:

        raise HTTPException(
            status_code=401,
            detail="Bearer authentication required",
        )

    try:

        key = _jwks().get_signing_key_from_jwt(
            credentials.credentials
        ).key

        claims = jwt.decode(
            credentials.credentials,
            key,
            algorithms=["RS256"],
            issuer=issuer + "/",
            audience=audience,
            options={
                "require": [
                    "exp",
                    "iss",
                    "aud",
                    "sub",
                ]
            },
        )

        roles_claim = os.getenv(
            "JWT_ROLES_CLAIM",
            os.getenv(
                "AUTH0_ROLE_NAMESPACE",
                "https://stateful-agent.com",
            ) + "/roles",
        )

        roles = claims.get(roles_claim, [])

        if not isinstance(roles, list):
            roles = []

        roles = [
            role
            for role in roles
            if isinstance(role, str) and role.strip()
        ]

        return {
            "sub": claims["sub"],
            "roles": roles,
        }

    except Exception as exc:

        logger.warning(
            "AUTH0_TOKEN_REJECTED error_type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token",
        ) from None


def require_reviewer(
    user: dict = Depends(current_user),
) -> dict:

    roles = set(user.get("roles") or [])

    if not roles.intersection(REVIEWER_ROLES):

        raise HTTPException(
            status_code=403,
            detail="Reviewer role required",
        )

    return user


def require_admin(
    user: dict = Depends(current_user),
) -> dict:

    if "admin" not in user.get("roles", []):

        raise HTTPException(
            status_code=403,
            detail="Admin role required",
        )

    return user