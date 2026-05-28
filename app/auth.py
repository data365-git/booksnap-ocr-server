import os
from fastapi import Header, HTTPException, status

API_SECRET = os.getenv("API_SECRET", "")

async def verify_token(authorization: str = Header(...)) -> None:
    """Validate Bearer token. Skipped if API_SECRET not set (local dev)."""
    if not API_SECRET:
        return  # local dev — no auth required
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or token != API_SECRET:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API token",
        )
