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

  4. MODEL SELECTION — Picks the right model automatically when the user sends
                       model="auto", using keyword analysis of their prompt and
                       their role.  Users can still override by naming a model.

  5. ROUTING         — Forwards the request to LiteLLM, which distributes
                       it to the correct vLLM backend.

  6. AUDIT LOGGING   — Records every request and response for compliance (audit.py).
                       The audit log captures BOTH the original model requested
                       and the model that was actually chosen, plus the reason.

WHY A GATEWAY?
--------------
Without a gateway, every application team would need to handle auth, rate
limiting, and audit logging themselves.  One gateway means one place to change
security policy, one place to monitor usage, and one place to add new features.

MODEL SELECTION MODES
---------------------
  Explicit   — user passes model="code" (or any alias). The gateway validates it
                against the user's allowed_models and uses it as-is.

  Automatic  — user passes model="auto" (or omits the model field entirely).
                The gateway calls infer_model() to pick the best model based on:
                  1. Keyword signals in the prompt (code, analysis, fast path)
                  2. Prompt length (long prompts → analysis model)
                  3. Role default (each role has a sensible fallback model)
                The chosen model is recorded in the audit log with its reason.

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


# ---------------------------------------------------------------------------
# AUTOMATIC MODEL INFERENCE
# ---------------------------------------------------------------------------

# When a user sends model="auto", the gateway picks the best model for them
# based on what they wrote.  This dict gives each role a sensible default
# for when no stronger signal is detected.
ROLE_DEFAULT_MODELS: dict[str, str] = {
    "developer":   "code",       # developers mostly write/review code
    "engineer":    "code",       # engineers default to technical model
    "executive":   "analysis",   # executives mostly read long documents
    "hr":          "general",    # HR: writing, policy, broad tasks
    "maintenance": "general",    # ops: procedures, incident reports
    "logistics":   "general",    # supply chain: emails, summaries
    "admin":       "general",    # admins: unrestricted, pick general as safe default
}

# Keywords that strongly suggest the user is working on code.
# Two or more hits → route to the "code" model.
_CODE_SIGNALS: list[str] = [
    "def ", "class ", "function", "import ", "return ",
    "code", "bug", "error", "exception", "traceback", "debug",
    "refactor", "unit test", "pytest", "sql", "query",
    "script", "algorithm", "syntax", "compile", "runtime",
    "variable", "loop", "array", "object", "method", "api",
]

# Keywords that suggest the user wants a detailed analysis of a long text.
# One hit OR a long prompt → route to the "analysis" model.
_ANALYSIS_SIGNALS: list[str] = [
    "summarise", "summarize", "summary", "analyse", "analyze",
    "analysis", "report", "document", "review this", "compare",
    "evaluate", "assess", "breakdown", "explain in detail",
    "key points", "bullet points", "executive summary",
]

# Prompts shorter than this character count are routed to the "fast" model
# (a small 1.5B model) because they are simple questions that don't need a
# large model — and the fast model responds in roughly half the time.
_FAST_PROMPT_MAX_CHARS: int = 80

# Prompts longer than this are almost certainly long-document tasks — route
# to the "analysis" model regardless of keywords.
_LONG_PROMPT_MIN_CHARS: int = 600


def infer_model(
    prompt: str,
    role: str,
    allowed_models: list[str],
) -> tuple[str, str]:
    """
    Automatically choose the best model for a prompt, given the user's role.

    This function implements the keyword-based routing strategy.  It is called
    when the user sends model="auto".  It never routes outside the user's
    allowed_models — RBAC is always respected even in auto mode.

    Strategy (checked in priority order)
    --------------------------------------
    1. CODE detection  — if 2+ code keywords are found AND the user's role
                         allows the code model → use "code"
    2. ANALYSIS detection — if 1+ analysis keywords are found, OR the prompt
                            is very long → use "analysis" (if allowed)
    3. FAST path       — if the prompt is very short (< 80 chars) → use "fast"
                         (saves GPU time; large model is overkill)
    4. Role default    — fall back to the role's pre-configured default model
    5. Final fallback  — use the first model in the user's allowed_models list

    Parameters
    ----------
    prompt        : The user's latest message (last item in the messages list).
    role          : The authenticated user's role (e.g. "developer", "hr").
    allowed_models: The list of model aliases this role is permitted to use.

    Returns
    -------
    (model_alias, reason)
        model_alias — the chosen model name, guaranteed to be in allowed_models
        reason      — a short human-readable string explaining the choice,
                      recorded in the audit log for transparency
    """
    prompt_lower = prompt.lower()
    prompt_len   = len(prompt)

    # --- 1. CODE signals -------------------------------------------------------
    code_hits = sum(1 for signal in _CODE_SIGNALS if signal in prompt_lower)
    if code_hits >= 2 and "code" in allowed_models:
        return "code", f"auto: {code_hits} code keywords detected"

    # --- 2. ANALYSIS signals ---------------------------------------------------
    analysis_hits = sum(1 for signal in _ANALYSIS_SIGNALS if signal in prompt_lower)
    if analysis_hits >= 1 and "analysis" in allowed_models:
        return "analysis", f"auto: analysis keyword detected ('{analysis_hits}' hits)"
    if prompt_len > _LONG_PROMPT_MIN_CHARS and "analysis" in allowed_models:
        return "analysis", f"auto: long prompt ({prompt_len} chars) → analysis model"

    # --- 3. FAST path (very short, simple question) ----------------------------
    if prompt_len < _FAST_PROMPT_MAX_CHARS and "fast" in allowed_models:
        return "fast", f"auto: short prompt ({prompt_len} chars) → fast model"

    # --- 4. Role default -------------------------------------------------------
    role_default = ROLE_DEFAULT_MODELS.get(role, "general")
    if role_default in allowed_models:
        return role_default, f"auto: role default for '{role}'"

    # --- 5. Final fallback -----------------------------------------------------
    # Should never reach here if USER_ROLES is configured correctly,
    # but we guard against it rather than crashing.
    return allowed_models[0], "auto: fallback to first allowed model"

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

    allowed_models = USER_ROLES[user.role]["allowed_models"]

    # --- Step 1: Model selection (explicit or automatic) ---
    #
    # Users have two ways to specify a model:
    #
    #   Explicit:  model="code"    → use that model (after checking permissions)
    #   Automatic: model="auto"    → let the gateway infer the best model from
    #                                the prompt text and the user's role
    #
    # "auto" never bypasses RBAC — infer_model() only picks from allowed_models.
    routing_reason: str
    if request.model.lower() in ("auto", ""):
        model_to_use, routing_reason = infer_model(
            prompt=request.messages[-1].content,
            role=user.role,
            allowed_models=allowed_models,
        )
    else:
        model_to_use  = request.model
        routing_reason = "explicit"

    # --- Step 1b: Authorisation ---
    # Reject explicit model requests that the role doesn't permit.
    # Auto-routed requests are always within allowed_models by construction.
    if model_to_use not in allowed_models:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Your role '{user.role}' cannot access model '{model_to_use}'. "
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
        "model":       model_to_use,     # resolved alias (may differ from request.model if "auto")
        "messages":    messages,
        "max_tokens":  effective_max_tokens,
        "temperature": request.temperature,
        "user":        user.user_id,     # passed to LiteLLM for its own logging
    }

    try:
        result = await _call_litellm(litellm_payload)
    except HTTPException as exc:
        error_message = exc.detail
        latency_ms = (time.perf_counter() - start_time) * 1000
        audit_logger.log_request(AuditEvent(
            user_id=user.user_id,
            username=user.username,
            role=user.role,
            department=user.department,
            model_requested=request.model,   # what the client asked for (may be "auto")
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

    # LiteLLM populates "model" with the real model name that served the request.
    model_served = result.get("model", model_to_use)

    # --- Step 6: Audit log ---
    # We record BOTH the original client request (model_requested) AND the
    # resolved model (model_served).  When routing_reason starts with "auto:"
    # the two will differ — this is intentional and auditable.
    audit_logger.log_request(AuditEvent(
        user_id=user.user_id,
        username=user.username,
        role=user.role,
        department=user.department,
        model_requested=f"{request.model} ({routing_reason})",
        model_served=model_served,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        status_code=200,
    ))

    # --- Step 7: Return structured response ---
    # The response tells the client which model was actually used.
    # If routing_reason contains "auto:", the client learns the inferred model
    # via served_by — useful for dashboards and debugging.
    return ChatResponse(
        id=result.get("id", request_id),
        model=model_to_use,     # the resolved model, not "auto"
        content=content,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        latency_ms=round(latency_ms, 2),
        served_by=model_served,
    )
