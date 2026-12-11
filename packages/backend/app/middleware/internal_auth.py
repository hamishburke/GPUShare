"""Internal authentication dependency for backend service.

All routes mounted in the backend require this header to prevent
direct access from the internet. Only the middleware should call
the backend, using INTERNAL_SECRET from the shared .env.
"""

import hmac

from fastapi import Header, HTTPException

from app.config import get_settings


async def require_internal(x_internal_token: str = Header(...)) -> None:
    """Verify that the request comes from the trusted middleware service."""
    secret = get_settings().INTERNAL_SECRET
    if not secret:
        raise HTTPException(status_code=500, detail="INTERNAL_SECRET not configured")
    if not hmac.compare_digest(x_internal_token.encode(), secret.encode()):
        raise HTTPException(status_code=403, detail="Forbidden")
