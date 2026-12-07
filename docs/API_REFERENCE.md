# API Reference

The Enterprise vLLM AI Platform exposes a REST API and a gRPC API. Both accept the same authentication tokens.

---

## 1. Authentication

The platform uses **JWT (JSON Web Token)** authentication. Every request must include a valid token.

### Getting a token

```bash
curl -X POST http://localhost:8080/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{
    "api_key": "your-gateway-api-key",
    "user_id": "alice@company.com",
    "role": "developer"
  }'
```

Response:
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "expires_in": 86400,
  "role": "developer",
  "user_id": "alice@company.com"
}
```

### Using the token

Include the token in every request as a Bearer header:
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```

**Token lifetime:** 24 hours. Tokens cannot be refreshed — request a new one when it expires.

**Valid roles:** `developer`, `engineer`, `executive`, `hr`, `maintenance`, `logistics`

Each role has a default model and rate limits (see section 6).

---

## 2. Chat Endpoint

**`POST /v1/chat`**

Send a message and get a response from the AI model.

### Request schema

```json
{
  "model": "general",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Your question here"}
  ],
  "max_tokens": 1024,
  "temperature": 0.7,
  "stream": false,
  "request_id": "optional-unique-id-for-tracing"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes | Model alias: `general`, `code`, `fast`, `analysis` |
| `messages` | array | Yes | List of chat turns. At least one `user` message required. |
| `max_tokens` | integer | No | Max tokens to generate. Default: 512. Max: 4096. |
| `temperature` | float | No | 0.0 = deterministic, 1.0 = creative. Default: 0.7. |
| `stream` | boolean | No | If true, response streams as Server-Sent Events. Default: false. |
| `request_id` | string | No | Your own ID for tracing this request in the audit log. |

### Response schema

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1734567890,
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Here is the answer to your question..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 128,
    "total_tokens": 170
  },
  "audit_id": "aud_xyz789"
}
```

### Examples by department

**Developer — Code review:**
```json
POST /v1/chat
{
  "model": "code",
  "messages": [
    {
      "role": "system",
      "content": "You are a senior software engineer. Review code for bugs, security issues, and style."
    },
    {
      "role": "user",
      "content": "Review this Python function:\n\ndef get_user(id):\n    return db.query('SELECT * FROM users WHERE id=' + id)"
    }
  ],
  "max_tokens": 800,
  "temperature": 0.2
}
```

**HR — Write a job description:**
```json
POST /v1/chat
{
  "model": "general",
  "messages": [
    {
      "role": "system",
      "content": "You are an HR specialist. Write clear, inclusive, professional job descriptions."
    },
    {
      "role": "user",
      "content": "Write a job description for a Senior Data Engineer. The role is remote, requires 5+ years of experience with Python, SQL, and cloud platforms."
    }
  ],
  "max_tokens": 1024,
  "temperature": 0.6
}
```

**Executive — Summarise a report:**
```json
POST /v1/chat
{
  "model": "analysis",
  "messages": [
    {
      "role": "system",
      "content": "You are an executive assistant. Summarise documents into concise bullet points for busy executives."
    },
    {
      "role": "user",
      "content": "Summarise the following quarterly report in 5 bullet points:\n\n[paste your report text here]"
    }
  ],
  "max_tokens": 400,
  "temperature": 0.3
}
```

**Logistics — Explain a shipping delay:**
```json
POST /v1/chat
{
  "model": "general",
  "messages": [
    {
      "role": "user",
      "content": "Order #ORD-99231 is 4 days late. The tracking shows it has been stuck at Chicago hub since Monday. Write a professional email to the customer explaining this and offering a 10% discount."
    }
  ],
  "max_tokens": 500,
  "temperature": 0.5
}
```

**Maintenance — Generate a runbook:**
```json
POST /v1/chat
{
  "model": "general",
  "messages": [
    {
      "role": "system",
      "content": "You are an experienced operations engineer. Write clear step-by-step runbooks."
    },
    {
      "role": "user",
      "content": "Write a runbook for responding to a PostgreSQL replication lag alert (lag > 60 seconds)."
    }
  ],
  "max_tokens": 1200,
  "temperature": 0.3
}
```

---

## 3. Models Endpoint

**`GET /v1/models`**

Returns the list of available model aliases and their status.

```bash
curl http://localhost:8080/v1/models \
  -H "Authorization: Bearer <token>"
```

Response:
```json
{
  "object": "list",
  "data": [
    {
      "id": "general",
      "object": "model",
      "description": "Qwen2.5-7B-Instruct — general-purpose assistant",
      "status": "ready",
      "backend_url": "http://vllm-general:8001/v1"
    },
    {
      "id": "code",
      "object": "model",
      "description": "Qwen2.5-Coder-7B-Instruct — code generation and review",
      "status": "ready",
      "backend_url": "http://vllm-code:8002/v1"
    },
    {
      "id": "fast",
      "object": "model",
      "description": "Qwen2.5-1.5B-Instruct — low-latency simple tasks",
      "status": "ready",
      "backend_url": "http://vllm-fast:8003/v1"
    },
    {
      "id": "analysis",
      "object": "model",
      "description": "Mistral-7B-Instruct — long documents and analysis",
      "status": "ready",
      "backend_url": "http://vllm-analysis:8004/v1"
    }
  ]
}
```

---

## 4. Health Endpoint

**`GET /health`**

Returns the health status of the gateway and all backend models. No authentication required.

```bash
curl http://localhost:8080/health
```

Response (all healthy):
```json
{
  "status": "healthy",
  "gateway": "ok",
  "timestamp": "2024-12-07T10:30:00Z",
  "backends": {
    "general":  {"status": "ok", "latency_ms": 12},
    "code":     {"status": "ok", "latency_ms": 14},
    "fast":     {"status": "ok", "latency_ms": 8},
    "analysis": {"status": "ok", "latency_ms": 15}
  }
}
```

Response (one backend down):
```json
{
  "status": "degraded",
  "gateway": "ok",
  "backends": {
    "general":  {"status": "ok",   "latency_ms": 12},
    "code":     {"status": "down", "error": "connection refused"},
    "fast":     {"status": "ok",   "latency_ms": 8},
    "analysis": {"status": "ok",   "latency_ms": 15}
  }
}
```

---

## 5. gRPC API

The gRPC interface gives lower overhead for high-volume internal services. It uses the same JWT authentication.

### Generating the Python client

```bash
pip install grpcio grpcio-tools
python -m grpc_tools.protoc \
  -I grpc/ \
  --python_out=. \
  --grpc_python_out=. \
  grpc/inference.proto
```

### Example gRPC call (Python)

```python
import grpc
import inference_pb2
import inference_pb2_grpc

# Connect to the gRPC server
channel = grpc.secure_channel(
    'localhost:50051',
    grpc.ssl_channel_credentials()   # use grpc.insecure_channel() for local dev
)
stub = inference_pb2_grpc.InferenceServiceStub(channel)

# Build the request
request = inference_pb2.ChatRequest(
    model="general",
    messages=[
        inference_pb2.Message(role="user", content="Summarise the Q3 results."),
    ],
    max_tokens=512,
    temperature=0.7,
    jwt_token="your-jwt-token-here",
)

# Send the request
response = stub.Chat(request)
print(response.content)
print(f"Tokens used: {response.usage.total_tokens}")
```

---

## 6. Rate Limits

Rate limits are applied per authenticated user, per minute.

| Role | Requests / minute | Max tokens / request | Max context (tokens) |
|---|---|---|---|
| `developer` | 60 | 4096 | 8192 |
| `engineer` | 60 | 4096 | 8192 |
| `executive` | 20 | 2048 | 8192 |
| `hr` | 30 | 2048 | 4096 |
| `maintenance` | 30 | 2048 | 4096 |
| `logistics` | 30 | 2048 | 4096 |

When a rate limit is exceeded, the response is:
```json
HTTP 429 Too Many Requests
{
  "error": "rate_limit_exceeded",
  "message": "You have exceeded 30 requests per minute for the 'hr' role.",
  "retry_after_seconds": 23
}
```

---

## 7. Error Codes

| HTTP Status | Error Code | Meaning |
|---|---|---|
| 400 | `bad_request` | Missing required field, or invalid JSON |
| 401 | `unauthorized` | No token provided, or token is invalid / expired |
| 403 | `forbidden` | Token is valid but the role does not have permission |
| 404 | `model_not_found` | The model alias you requested does not exist |
| 422 | `validation_error` | Request body failed schema validation (see `details` field) |
| 429 | `rate_limit_exceeded` | Too many requests; see `retry_after_seconds` |
| 500 | `internal_error` | Unexpected server error; logged automatically |
| 502 | `backend_unavailable` | The vLLM backend is down or overloaded |
| 503 | `service_unavailable` | The entire gateway is overloaded |

All error responses have this shape:
```json
{
  "error": "error_code",
  "message": "Human-readable explanation",
  "request_id": "req_abc123",
  "timestamp": "2024-12-07T10:30:00Z"
}
```

---

## 8. SDK Examples

Complete Python snippets for each department. Copy and paste these into your scripts.

### Setup (all examples share this)

```python
import requests

GATEWAY_URL = "http://localhost:8080"
TOKEN = "your-jwt-token"   # get from POST /v1/auth/token

HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json",
}

def chat(model: str, messages: list, max_tokens: int = 512, temperature: float = 0.7) -> str:
    """Send a chat request and return the assistant's reply."""
    response = requests.post(
        f"{GATEWAY_URL}/v1/chat",
        headers=HEADERS,
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
```

### Developer — Code review

```python
code = """
def get_user(id):
    return db.query('SELECT * FROM users WHERE id=' + id)
"""

reply = chat(
    model="code",
    messages=[
        {"role": "system", "content": "You are a senior engineer. Review code for bugs and security issues."},
        {"role": "user", "content": f"Review this code:\n\n{code}"},
    ],
    temperature=0.1,
)
print(reply)
```

### HR — Generate interview questions

```python
reply = chat(
    model="general",
    messages=[
        {"role": "system", "content": "You are an experienced HR professional."},
        {"role": "user", "content": "Create 8 behavioral interview questions for a Senior Data Engineer role."},
    ],
    max_tokens=600,
)
print(reply)
```

### Executive — Summarise a report

```python
with open("quarterly_report.txt") as f:
    report = f.read()

reply = chat(
    model="analysis",
    messages=[
        {"role": "system", "content": "Summarise the following report in 5 bullet points for an executive audience."},
        {"role": "user", "content": report},
    ],
    max_tokens=300,
    temperature=0.3,
)
print(reply)
```

### Logistics — Draft a delay notification

```python
reply = chat(
    model="general",
    messages=[
        {"role": "user", "content": (
            "Order #ORD-99231 is delayed by 4 days due to a storm in Chicago. "
            "Write a professional customer notification email offering a 10% discount code DELAY10."
        )},
    ],
    max_tokens=400,
)
print(reply)
```

### Maintenance — Analyse an error log

```python
with open("error.log") as f:
    log = f.read()[-3000:]   # last 3000 chars

reply = chat(
    model="general",
    messages=[
        {"role": "system", "content": "You are a senior DevOps engineer. Analyse logs and identify root causes."},
        {"role": "user", "content": f"Identify the root cause in this error log:\n\n{log}"},
    ],
    max_tokens=600,
    temperature=0.2,
)
print(reply)
```
