"""
gateway/auth.py — JWT Authentication and Role-Based Access Control (RBAC)

OVERVIEW
--------
Every request to the Enterprise AI Gateway must carry a valid JWT token.
This module handles three things:

  1. ROLE DEFINITIONS   — which models each job role can use, and how many
                          requests per minute they are allowed to make.

  2. TOKEN LIFECYCLE    — issuing tokens at login and verifying them on
                          every protected request.

  3. FASTAPI DEPENDENCIES — drop-in Depends() callables that any route
                            can use to enforce authentication and role checks.

WHY RBAC?
---------
In a large enterprise, not every employee should have access to every AI model.
A logistics coordinator does not need a code-generation model.
A developer does not need unlimited tokens on the most expensive model.
RBAC lets one platform serve everyone while keeping costs and risk controlled.

EXTENDING THIS
--------------
In production, replace the demo token endpoint (which accepts any password)
with calls to your identity provider — Active Directory, Okta, Auth0, etc.
The rest of this module stays the same regardless of how tokens are issued.
"""

import os
import time
import uuid
from typing import Callable

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# Read the signing secret from the environment.  Never hard-code this in
# production — rotate it whenever you suspect it has leaked.
JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "change-me-in-production")

# HS256 is the standard symmetric algorithm for internal services.
# Use RS256 (asymmetric) if you need tokens that external services can verify
# without sharing the secret key.
JWT_ALGORITHM: str = "HS256"

# Tokens expire after 8 hours — a typical working day.
# Shorter expiry (e.g. 1 hour) is safer but requires more frequent re-login.
JWT_EXPIRY_SECONDS: int = 8 * 60 * 60  # 28,800 seconds


# ---------------------------------------------------------------------------
# ROLE DEFINITIONS
# ---------------------------------------------------------------------------

# Each entry defines what a user in that role is allowed to do.
# This dict is the single source of truth for access control across the
# entire platform — the rate limiter, the gateway, and the UI all read it.
USER_ROLES: dict[str, dict] = {
    "developer": {
        # Developers need the code model for reviews, the general model for
        # documentation, and the fast model for quick look-ups.
        "allowed_models": ["code", "general", "fast"],
        "requests_per_minute": 60,       # Active coding sessions generate many requests
        "max_tokens": 4096,              # Code can be long
        "description": "Software developer — code generation, review, documentation",
    },
    "engineer": {
        # Engineers (data, ML, platform) are power users with broad model access.
        "allowed_models": ["code", "general", "analysis", "fast"],
        "requests_per_minute": 60,
        "max_tokens": 4096,
        "description": "Engineer — technical analysis, architecture, data work",
    },
    "executive": {
        # Executives (CTO, CEO, VP) need summaries and analysis but send fewer
        # requests.  They get the analysis model for long documents.
        "allowed_models": ["general", "analysis"],
        "requests_per_minute": 20,
        "max_tokens": 2048,
        "description": "Executive (CTO/CEO/VP) — briefings, summaries, decisions",
    },
    "hr": {
        # HR uses the general model for policies, job descriptions, and
        # communications.  No code model needed.
        "allowed_models": ["general", "fast"],
        "requests_per_minute": 30,
        "max_tokens": 2048,
        "description": "Human Resources — policies, job descriptions, communications",
    },
    "maintenance": {
        # Maintenance and operations teams need quick answers from runbooks
        # and troubleshooting guides.  The fast model keeps latency low.
        "allowed_models": ["general", "fast"],
        "requests_per_minute": 30,
        "max_tokens": 1024,
        "description": "Maintenance/Operations — runbooks, incident response, guides",
    },
    "logistics": {
        # Logistics teams query route summaries, shipment notes, and supplier
        # communications.
        "allowed_models": ["general", "fast"],
        "requests_per_minute": 30,
        "max_tokens": 1024,
        "description": "Logistics — shipping, routes, supplier communications",
    },
    "admin": {
        # Platform administrators have unrestricted access.  Assign this role
        # only to the team managing the AI platform itself.
        "allowed_models": ["general", "code", "fast", "analysis"],
        "requests_per_minute": 120,
        "max_tokens": 4096,
        "description": "Platform administrator — full access, monitoring, management",
    },
}


# ---------------------------------------------------------------------------
# TOKEN DATA MODEL
# ---------------------------------------------------------------------------

class JWTPayload(BaseModel):
    """
    The structured data embedded inside every JWT token.

    When a user logs in, we sign this payload and return it as a token string.
    When a user makes a request, we decode the token back into this model
    to know who they are and what they are allowed to do — without hitting
    a database on every request.

    Fields
    ------
    user_id    : Unique identifier for the user (UUID or LDAP DN in production)
    username   : Human-readable login name shown in audit logs
    role       : One of the keys in USER_ROLES — drives all access decisions
    department : Free-text department label for audit and cost reporting
    issued_at  : Unix timestamp when this token was created
    expires_at : Unix timestamp when this token expires
    """

    user_id: str
    username: str
    role: str
    department: str
    issued_at: float
    expires_at: float


# ---------------------------------------------------------------------------
# TOKEN CREATION
# ---------------------------------------------------------------------------

def create_access_token(
    user_id: str,
    username: str,
    role: str,
    department: str,
) -> str:
    """
    Issue a signed JWT token for a successfully authenticated user.

    Parameters
    ----------
    user_id    : Unique user identifier (UUID, employee ID, etc.)
    username   : Login name (e.g. "alice.smith")
    role       : Role key from USER_ROLES (e.g. "developer")
    department : Department label (e.g. "Engineering", "HR")

    Returns
    -------
    A signed JWT string the client must include in every subsequent request
    as:  Authorization: Bearer <token>

    How JWT signing works
    ~~~~~~~~~~~~~~~~~~~~~
    The payload is a JSON dict.  We sign it with the secret key using HMAC-SHA256.
    Anyone can base64-decode and read the payload (it is NOT encrypted).
    But only someone with the secret key can produce a valid signature.
    So we can trust the contents as long as the signature verifies.
    """
    if role not in USER_ROLES:
        raise ValueError(f"Unknown role '{role}'. Valid roles: {list(USER_ROLES)}")

    now = time.time()
    payload = {
        "user_id":    user_id,
        "username":   username,
        "role":       role,
        "department": department,
        "issued_at":  now,
        "expires_at": now + JWT_EXPIRY_SECONDS,
        # Standard JWT claim — also checked by python-jose during decode
        "exp":        now + JWT_EXPIRY_SECONDS,
    }

    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


# ---------------------------------------------------------------------------
# TOKEN VERIFICATION
# ---------------------------------------------------------------------------

def verify_token(token: str) -> JWTPayload:
    """
    Decode and validate a JWT token string.

    This is called on every protected request.  It:
      1. Checks the HMAC signature (rejects tampered tokens)
      2. Checks the expiry timestamp (rejects stale tokens)
      3. Checks the role is still valid (rejects tokens from deleted roles)
      4. Returns the structured payload so the caller knows who the user is

    Raises
    ------
    HTTPException 401 if the token is missing, malformed, expired, or carries
    an unknown role.  The client must re-authenticate.

    Parameters
    ----------
    token : Raw JWT string from the Authorization header (without "Bearer ")
    """
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Token is invalid or has expired. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        # python-jose verifies signature and expiry automatically.
        raw = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except JWTError:
        # JWTError covers: bad signature, expired token, malformed JSON, etc.
        raise credentials_error

    # Double-check the role is still in our system.
    # This catches tokens issued for a role that was later removed.
    if raw.get("role") not in USER_ROLES:
        raise credentials_error

    return JWTPayload(**{k: raw[k] for k in JWTPayload.model_fields})


# ---------------------------------------------------------------------------
# FASTAPI DEPENDENCIES
# ---------------------------------------------------------------------------

# HTTPBearer extracts the token from the Authorization: Bearer <token> header.
# auto_error=False means we return a 401 ourselves with a clearer message.
_bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> JWTPayload:
    """
    FastAPI dependency — extracts and verifies the JWT from every request.

    Usage in a route:
        @app.post("/v1/chat")
        async def chat(user: JWTPayload = Depends(get_current_user)):
            ...

    If the token is missing or invalid the request is rejected with 401
    before the route function is ever called.
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No authentication token provided. "
                   "Include: Authorization: Bearer <your-token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return verify_token(credentials.credentials)


def require_role(*allowed_roles: str) -> Callable:
    """
    Factory that returns a FastAPI dependency enforcing role membership.

    Usage in a route that only executives should reach:
        @app.get("/v1/admin/audit-logs")
        async def get_logs(user: JWTPayload = Depends(require_role("admin", "executive"))):
            ...

    Parameters
    ----------
    *allowed_roles : One or more role keys from USER_ROLES.

    Returns
    -------
    An async FastAPI dependency that returns the verified JWTPayload if the
    user's role is in allowed_roles, or raises HTTP 403 Forbidden otherwise.
    """
    async def _check(user: JWTPayload = Depends(get_current_user)) -> JWTPayload:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Your role '{user.role}' is not permitted to access this endpoint. "
                    f"Required roles: {list(allowed_roles)}"
                ),
            )
        return user

    return _check
