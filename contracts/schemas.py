"""
contracts/schemas.py — Enterprise AI Gateway Data Contracts

WHAT IS A DATA CONTRACT?
-------------------------
A data contract is a formal, versioned agreement about the shape of data
flowing between two systems.  Think of it like a legal contract between
the client (your application, your frontend, your colleague's service) and
the server (this gateway).

It answers questions like:
  - "What fields must I send in a request?"
  - "What fields will I always get back in a response?"
  - "What happens if I send an invalid value?"

WHY DO CONTRACTS MATTER IN ENTERPRISE?
---------------------------------------
In a large company, dozens of teams may integrate with the AI gateway:
the HR team's internal portal, the developer CLI tool, the executive
dashboard, the logistics mobile app.  Without a contract, each team has
to read the source code (or worse, guess) what the API expects.

With Pydantic models as contracts:
  - Validation happens automatically — bad requests are rejected with a
    clear error message, not a cryptic 500.
  - Auto-generated OpenAPI documentation is always accurate.
  - Type hints let IDEs autocomplete field names for client developers.
  - JSON Schema can be exported for use in non-Python clients.

HOW TO EXTEND THESE CONTRACTS
-------------------------------
1. Add a new field to the relevant model.
2. If the field is required, existing clients will break — make it Optional
   with a default value to keep backwards compatibility.
3. Bump the API version (e.g. /v2/chat) if you need a breaking change.
4. Update the json_schema_extra examples so the documentation stays current.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """
    One message in a conversation.

    Mirrors the OpenAI chat-completions message format so that client code
    written for the OpenAI SDK works with minimal changes.

    Fields
    ------
    role    : Who sent this message.
              "system"    — background instructions (not shown to the user)
              "user"      — the person's input
              "assistant" — the model's previous reply (for multi-turn chat)
    content : The text of the message.  Capped at 32,000 characters to
              prevent accidentally sending an entire file as a single message.
    """

    role: Literal["system", "user", "assistant"]
    content: str = Field(
        ...,
        max_length=32_000,
        description="The text content of the message.",
    )


class ChatRequest(BaseModel):
    """
    A complete AI chat request submitted by an enterprise user.

    Used by: POST /v1/chat
    Validated by: FastAPI automatically before the route handler runs.

    Fields
    ------
    model              : Which AI model to use.  Must be one of the aliases
                         defined in litellm/config.yaml and allowed for the
                         user's role.  Defaults to "general" so simple clients
                         do not need to know about model selection.

    messages           : The conversation history.  At least one message is
                         required.  Provide the full history for multi-turn
                         conversations so the model has context.

    max_tokens         : Hard cap on the response length.  If not set, the
                         gateway uses the role's maximum.

    temperature        : Controls randomness.  0.0 = deterministic (best for
                         factual tasks like classification).  1.0 = creative
                         (better for drafting text).

    stream             : Set to true for streaming responses (not yet
                         implemented in this version — reserved for future use).

    department_context : An optional system-level instruction prepended to
                         every conversation.  Useful for departments that
                         always want the AI to behave a certain way:
                         e.g. "You are an HR assistant for Acme Corp.
                              Always respond in formal English."
    """

    model: str = Field(
        default="general",
        description="Model alias: 'general', 'code', 'fast', or 'analysis'.",
    )
    messages: list[Message] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Conversation history. Must include at least one user message.",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=4096,
        description="Maximum tokens in the response. Defaults to the role's limit.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Response randomness. 0 = deterministic, 1 = balanced, 2 = creative.",
    )
    stream: bool = Field(
        default=False,
        description="Enable streaming responses (future feature).",
    )
    department_context: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="System instruction prepended to the conversation for department-specific behaviour.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "model": "code",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Review this Python function for bugs:\ndef add(a, b):\n    return a - b",
                        }
                    ],
                    "temperature": 0.3,
                    "department_context": "You are a senior software engineer reviewing code for security and correctness.",
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# RESPONSE MODELS
# ---------------------------------------------------------------------------

class Usage(BaseModel):
    """
    Token usage for a single AI request.

    Used for cost tracking and reporting.  Token counts drive the billing
    calculation in both GPU-hour and per-token pricing models.

    Fields
    ------
    prompt_tokens     : Tokens consumed by the input (system prompt + messages).
    completion_tokens : Tokens generated in the response.
    total_tokens      : Sum of the two above.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    """
    The response from a successful AI chat request.

    Returned by: POST /v1/chat

    Fields
    ------
    id         : Unique identifier for this response.  Use this to correlate
                 responses with audit log entries (search audit.log for this id).
    model      : The model alias that was requested.
    content    : The AI's response text.
    usage      : Token counts for cost tracking.
    latency_ms : How long the request took end-to-end (gateway + LiteLLM + vLLM).
    served_by  : The actual vLLM model instance that generated this response.
                 May differ from `model` if LiteLLM used a fallback.
    """

    id: str
    model: str
    content: str
    usage: Usage
    latency_ms: float
    served_by: str


# ---------------------------------------------------------------------------
# AUTHENTICATION MODELS
# ---------------------------------------------------------------------------

class TokenRequest(BaseModel):
    """
    Credentials submitted to obtain a JWT access token.

    Used by: POST /v1/auth/token

    Fields
    ------
    username   : The user's login name.
    password   : The user's password.  In demo mode, use "enterprise123".
                 In production, this is verified against your identity provider.
    role       : The role to request.  Must match one of the keys in USER_ROLES.
                 In production, the role is determined by the identity provider,
                 not supplied by the user.
    department : Free-text department label for audit logs and cost allocation.
    """

    username:   str = Field(..., min_length=1, max_length=100)
    password:   str = Field(..., min_length=1)
    role:       str = Field(..., description="One of: developer, engineer, executive, hr, maintenance, logistics, admin")
    department: str = Field(..., min_length=1, max_length=100)


class TokenResponse(BaseModel):
    """
    The JWT token returned after successful authentication.

    Used by: POST /v1/auth/token (response)

    Fields
    ------
    access_token   : The signed JWT string.  Include it in every subsequent
                     request as: Authorization: Bearer <access_token>
    token_type     : Always "bearer" — the standard OAuth2 token type.
    expires_in     : Seconds until the token expires (28,800 = 8 hours).
    role           : The user's assigned role (confirms what was granted).
    allowed_models : The list of model aliases this role can access.
                     Clients can use this to build a model-selector UI.
    """

    access_token:   str
    token_type:     str = "bearer"
    expires_in:     int = 28_800
    role:           str
    allowed_models: list[str]


# ---------------------------------------------------------------------------
# ERROR MODEL
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """
    Structured error returned when a request fails.

    All errors from the gateway follow this shape so clients can parse
    them programmatically instead of matching on free-text strings.

    Fields
    ------
    error      : Short error category (e.g. "AuthenticationError", "RateLimitError").
    detail     : Human-readable explanation of what went wrong.
    request_id : UUID to include in support tickets.  Search the audit log for
                 this ID to find the full context of the failed request.
    """

    error:      str
    detail:     str
    request_id: str


# ---------------------------------------------------------------------------
# AUDIT LOG ENTRY (for the /v1/admin/audit endpoint)
# ---------------------------------------------------------------------------

class AuditLogEntry(BaseModel):
    """
    A single row from the audit log, returned by the audit query endpoint.

    Mirrors the AuditEvent dataclass in gateway/audit.py but as a Pydantic
    model so FastAPI can serialise and document it in the OpenAPI spec.

    Fields
    ------
    See gateway/audit.py AuditEvent for field descriptions.
    """

    event_id:          str
    timestamp:         str
    user_id:           str
    username:          str
    role:              str
    department:        str
    model_requested:   str
    model_served:      str
    prompt_tokens:     int
    completion_tokens: int
    latency_ms:        float
    status_code:       int
    error_message:     Optional[str] = None
