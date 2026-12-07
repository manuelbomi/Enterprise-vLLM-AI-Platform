"""
gateway/main.py — Enterprise AI Gateway (FastAPI Application)

OVERVIEW
--------
This is the single entry point for all AI requests across the enterprise.
Every department — from developers writing code to HR drafting job postings
to logistics managers summarising shipment notes — sends requests here.

The gateway does five things before forwarding a request to the AI backend:

  1. AUTHENTICATION  — Verifies the JWT token (see auth.py).
                       Unauthenticated requests are rejected immediately.

  2. AUTHORISATION   — Checks that the requested model is in the user's
                       allowed_models list for their role.

  3. RATE LIMITING   — Enforces per-user, per-role request budgets (rate_limiter.py).

  4. ROUTING         — Forwards the request to LiteLLM, which distributes
                       it to the correct vLLM backend.

  5. AUDIT LOGGING   — Records every request and response for compliance (audit.py).

WHY A GATEWAY?
--------------
Without a gateway, every application team would need to handle auth, rate
limiting, and audit logging themselves.  One gateway means one place to change
security policy, one place to monitor usage, and one place to add new features.

ENVIRONMENT VARIABLES
---------------------
  LITELLM_URL       Base URL of the LiteLLM proxy (default: http://localhost:4000)
  CORS_ORIGINS      Comma-separated list of allowed origins (default: *)
  JWT_SECRET_KEY    Secret for signing/verifying JWTs (see auth.py)
  AUDIT_LOG_PATH    Where to write the audit log (default: audit.log)
"""

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from contracts.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    TokenRequest,
    TokenResponse,
    Usage,
)
from gateway.audit import AuditEvent, audit_logger
from gateway.auth import USER_ROLES, JWTPayload, create_access_token, get_current_user
from gateway.rate_limiter import rate_limiter

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

LITELLM_URL: str = os.getenv("LITELLM_URL", "http://localhost:4000")
GATEWAY_VERSION: str = "1.0.0"

# CORS_ORIGINS controls which web origins can call this API from a browser.
# In production, list your internal domain(s) explicitly instead of "*".
_cors_origins_raw = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS: list[str] = (
    ["*"] if _cors_origins_raw == "*"
    else [o.strip() for o in _cors_origins_raw.split(",")]
)


# ---------------------------------------------------------------------------
# APPLICATION LIFECYCLE
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs startup and shutdown logic around the FastAPI application.

    On startup  : logs that the gateway is ready and prints the LiteLLM URL.
    On shutdown : logs a clean shutdown message so operators know the process
                  ended intentionally rather than crashing.
    """
    print(f"Enterprise AI Gateway v{GATEWAY_VERSION} starting up.")
    print(f"Routing AI requests to LiteLLM at: {LITELLM_URL}")
    print(f"CORS allowed origins: {CORS_ORIGINS}")
    yield
    print("Enterprise AI Gateway shutting down cleanly.")


# ---------------------------------------------------------------------------
# APPLICATION INSTANCE
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Enterprise AI Gateway",
    version=GATEWAY_VERSION,
    description=(
        "A production-grade API gateway that routes enterprise AI requests "
        "through LiteLLM to vLLM-served open-weight models.\n\n"
        "**Who uses this?**\n"
        "- Developers: code review, documentation, debugging help\n"
        "- Engineers: data analysis, architecture decisions\n"
        "- Executives: document summarisation, strategic briefings\n"
        "- HR: job descriptions, policy drafts, interview questions\n"
        "- Maintenance: runbooks, incident response guides\n"
        "- Logistics: shipment summaries, supplier communications\n\n"
        "**How to authenticate:**\n"
        "1. POST /v1/auth/token with your credentials to get a JWT token.\n"
        "2. Include it in every request: `Authorization: Bearer <token>`\n"
    ),
    lifespan=lifespan,
    docs_url="/docs",         # Swagger UI
    redoc_url="/redoc",       # ReDoc UI
)

# Allow browser-based frontends to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# HELPER: forward request to LiteLLM
# ---------------------------------------------------------------------------

async def _call_litellm(payload: dict) -> dict:
    """
    Send a chat-completions request to the LiteLLM proxy and return the result.

    LiteLLM speaks the OpenAI chat-completions wire format, so we can use
    the standard {"model": ..., "messages": [...]} payload regardless of
    which underlying vLLM model will actually serve the request.

    Parameters
    ----------
    payload : A dict ready to be JSON-serialised and POSTed to LiteLLM.

    Returns
    -------
    The parsed JSON response from LiteLLM.

    Raises
    ------
    HTTPException 502 if LiteLLM is unreachable or returns an error.
    """
    url = f"{LITELLM_URL}/chat/completions"

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.ConnectError:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"Cannot reach LiteLLM at {LITELLM_URL}. "
                    "Check that the LiteLLM proxy container is running."
                ),
            )
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"LiteLLM returned an error: {exc.response.text}",
            )


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    summary="Health check",
    tags=["Operations"],
)
async def health_check() -> dict:
    """
    Returns the gateway's health status.

    Used by:
    - Kubernetes liveness and readiness probes
    - Load balancer health checks
    - Monitoring systems (Prometheus blackbox exporter)

    A 200 response means the gateway process is running.
    It does NOT guarantee that LiteLLM or vLLM backends are healthy —
    use the /v1/models endpoint or the LiteLLM health endpoint for that.
    """
    return {"status": "healthy", "version": GATEWAY_VERSION}


@app.post(
    "/v1/auth/token",
    response_model=TokenResponse,
    summary="Get an authentication token",
    tags=["Authentication"],
)
async def get_token(request: TokenRequest) -> TokenResponse:
    """
    Exchange username + password for a JWT access token.

    DEMO MODE
    ~~~~~~~~~
    This endpoint accepts any password equal to "enterprise123" for any
    username.  This is intentional for the demo — replace this check with
    a call to your identity provider (Active Directory, Okta, Auth0) before
    deploying to production.

    Real authentication flow:
      1. Receive username + password
      2. Verify against LDAP / Active Directory / Okta
      3. Look up the user's role and department from the directory
      4. Issue a JWT token

    Parameters
    ----------
    request : TokenRequest with username, password, role, department.

    Returns
    -------
    TokenResponse with the JWT token and metadata about what the user can do.
    """
    # DEMO: accept any password equal to the shared demo password.
    # PRODUCTION: replace this block with your identity provider check.
    DEMO_PASSWORD = "enterprise123"
    if request.password != DEMO_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials. Use password 'enterprise123' in demo mode.",
        )

    if request.role not in USER_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown role '{request.role}'. Valid roles: {list(USER_ROLES)}",
        )

    user_id = str(uuid.uuid4())  # In production: look up from your user directory
    token = create_access_token(
        user_id=user_id,
        username=request.username,
        role=request.role,
        department=request.department,
    )

    role_config = USER_ROLES[request.role]
    return TokenResponse(
        access_token=token,
        role=request.role,
        allowed_models=role_config["allowed_models"],
    )


@app.get(
    "/v1/models",
    summary="List available AI models",
    tags=["Models"],
)
async def list_models(user: JWTPayload = Depends(get_current_user)) -> dict:
    """
    Returns the list of AI models available to the authenticated user.

    Each user only sees the models their role allows.  A developer sees
    the code and general models; an HR manager sees only the general model.

    Model information is fetched live from LiteLLM so it always reflects
    what is actually deployed and healthy.
    """
    # Fetch the full model list from LiteLLM
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get(f"{LITELLM_URL}/models")
            resp.raise_for_status()
            all_models = resp.json()
        except Exception:
            # If LiteLLM is unavailable, return the role's static model list.
            all_models = {"data": []}

    # Filter to only the models this user's role can access.
    allowed = set(USER_ROLES[user.role]["allowed_models"])
    visible_models = [
        m for m in all_models.get("data", [])
        if m.get("id") in allowed
    ]

    return {
        "data": visible_models,
        "your_allowed_models": list(allowed),
        "role": user.role,
    }


@app.post(
    "/v1/chat",
    response_model=ChatResponse,
    summary="Send a message to an AI model",
    tags=["AI"],
)
async def chat(
    request: ChatRequest,
    user: JWTPayload = Depends(get_current_user),
) -> ChatResponse:
    """
    The main AI endpoint — forwards a conversation to the requested model.

    This endpoint is used by all enterprise departments:
      - Developers send code for review or ask for debugging help
      - Executives send documents for summarisation
      - HR sends job description drafts for improvement
      - Maintenance sends error codes for troubleshooting guidance
      - Logistics sends shipment data for summary reports

    Flow
    ----
    1. Verify the user's JWT token (via Depends)
    2. Check the user's role allows the requested model
    3. Check the user's rate limit
    4. Optionally prepend a department context as a system message
    5. Forward to LiteLLM and wait for the response
    6. Record the full event in the audit log
    7. Return the response to the user

    Parameters
    ----------
    request : ChatRequest — the conversation and model selection.
    user    : JWTPayload — the authenticated user (injected by FastAPI).
    """
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()
    error_message: str | None = None
    result: dict[str, Any] = {}

    # --- Step 1: Authorisation ---
    # Check the user's role allows the model they requested.
    allowed_models = USER_ROLES[user.role]["allowed_models"]
    if request.model not in allowed_models:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Your role '{user.role}' cannot access model '{request.model}'. "
                f"Your allowed models are: {allowed_models}"
            ),
        )

    # --- Step 2: Rate limiting ---
    rate_limiter.check_rate_limit(user_id=user.user_id, role=user.role)

    # --- Step 3: Build the message list ---
    messages = [m.model_dump() for m in request.messages]

    # If the user provided department_context, prepend it as a system message.
    # This lets departments inject standing instructions without changing every prompt.
    # Example: HR can always prepend "You are an HR policy assistant for Acme Corp."
    if request.department_context:
        messages.insert(0, {
            "role": "system",
            "content": request.department_context,
        })

    # Cap max_tokens at the role's limit to prevent runaway costs.
    role_max = USER_ROLES[user.role]["max_tokens"]
    effective_max_tokens = (
        min(request.max_tokens, role_max)
        if request.max_tokens is not None
        else role_max
    )

    # --- Step 4: Call LiteLLM ---
    litellm_payload = {
        "model":      request.model,
        "messages":   messages,
        "max_tokens": effective_max_tokens,
        "temperature": request.temperature,
        "user":       user.user_id,     # Passed to LiteLLM for its own logging
    }

    try:
        result = await _call_litellm(litellm_payload)
    except HTTPException as exc:
        error_message = exc.detail
        # Log the failed request before re-raising
        latency_ms = (time.perf_counter() - start_time) * 1000
        audit_logger.log_request(AuditEvent(
            user_id=user.user_id,
            username=user.username,
            role=user.role,
            department=user.department,
            model_requested=request.model,
            model_served="",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            status_code=exc.status_code,
            error_message=error_message,
        ))
        raise

    latency_ms = (time.perf_counter() - start_time) * 1000

    # --- Step 5: Extract response fields ---
    choice = result["choices"][0]
    content = choice["message"]["content"]
    usage_raw = result.get("usage", {})
    prompt_tokens     = usage_raw.get("prompt_tokens", 0)
    completion_tokens = usage_raw.get("completion_tokens", 0)

    # LiteLLM populates the "model" field with the actual model name that served the request.
    model_served = result.get("model", request.model)

    # --- Step 6: Audit log ---
    audit_logger.log_request(AuditEvent(
        user_id=user.user_id,
        username=user.username,
        role=user.role,
        department=user.department,
        model_requested=request.model,
        model_served=model_served,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        status_code=200,
    ))

    # --- Step 7: Return structured response ---
    return ChatResponse(
        id=result.get("id", request_id),
        model=request.model,
        content=content,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        latency_ms=round(latency_ms, 2),
        served_by=model_served,
    )
