# Enterprise vLLM AI Platform

**A production-ready, self-hosted AI platform that lets every department in your company use large language models — securely, efficiently, and at a fraction of the cost of hosted APIs.**

> Built on [vLLM](https://github.com/vllm-project/vllm) for high-throughput model serving and [LiteLLM](https://github.com/BerriAI/litellm) for intelligent routing and governance.

<img src="docs/images/architecture.svg" alt="System Architecture" width="100%" />

---

## What This Project Is

Large language models (LLMs) are genuinely useful in every part of a company:

- A **developer** wants a code review without pasting their code into a public website
- An **HR manager** wants to draft job descriptions faster
- A **CTO** wants to turn a 40-page engineering report into a 5-bullet board update
- A **logistics coordinator** wants to quickly write a supplier escalation email
- A **maintenance technician** wants step-by-step troubleshooting guidance
- A **CEO** wants a plain-English translation of a technical architecture decision

The usual solution is to call a hosted API like OpenAI. That works, but it has three problems for an enterprise:

1. **Cost** — at high volume, per-token pricing adds up fast
2. **Privacy** — your data leaves the building (a problem for PII, PHI, financial data)
3. **Control** — you depend on a third party for uptime, rate limits and pricing changes

This platform solves all three. It runs **open-weight models on your own GPUs**, wraps them in a **secure, role-aware API gateway**, and uses **LiteLLM** to route each request to the right model automatically.

---

## Who Uses What

<img src="docs/images/user_roles.svg" alt="User Roles and Models" width="100%" />

| Department | Role | AI Model | Why This Model |
|---|---|---|---|
| Engineering | Developer | `code` — Qwen2.5-Coder-7B | Fine-tuned specifically on code |
| Engineering | Engineer | `code` / `general` | Code + architecture analysis |
| C-Suite | Executive | `analysis` — Mistral-7B | Long-context document summarisation |
| Human Resources | HR | `general` — Qwen2.5-7B | Professional writing, broad knowledge |
| Operations | Maintenance | `general` | Step-by-step operational guidance |
| Supply Chain | Logistics | `general` | Business writing, analysis |

Different roles have different **rate limits**, **token budgets** and **allowed models** — all enforced automatically by the gateway. A junior developer cannot accidentally run expensive long-context analysis queries; an executive cannot call the code model.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [How vLLM Works — the Core Technology](#2-how-vllm-works--the-core-technology)
3. [How LiteLLM Fits In — Routing and Governance](#3-how-litellm-fits-in--routing-and-governance)
4. [The API Gateway — Auth, RBAC and Audit](#4-the-api-gateway--auth-rbac-and-audit)
5. [Data Contracts — What Every API Call Looks Like](#5-data-contracts--what-every-api-call-looks-like)
6. [Department Use Cases and Examples](#6-department-use-cases-and-examples)
7. [Quickstart — Running Locally in 10 Minutes](#7-quickstart--running-locally-in-10-minutes)
8. [Full Production Deployment](#8-full-production-deployment)
9. [Monitoring and Observability](#9-monitoring-and-observability)
10. [The gRPC API — High-Throughput Internal Services](#10-the-grpc-api--high-throughput-internal-services)
11. [Security and Governance](#11-security-and-governance)
12. [Extending the Platform](#12-extending-the-platform)
13. [How the Gateway Decides Which Model to Use — Routing Strategies](#13-how-the-gateway-decides-which-model-to-use--routing-strategies)
14. [Rate Limiting — How the Platform Controls Usage](#14-rate-limiting--how-the-platform-controls-usage)
15. [Repository Layout](#15-repository-layout)

---

## 1. System Architecture

Here is the full picture of how a request travels through the platform:

<img src="docs/images/routing_flow.svg" alt="Request Routing Flow" width="100%" />

**Step by step:**

1. A user sends a request to the **Enterprise AI Gateway** (a FastAPI web server on port 8080)
2. The gateway **authenticates** the request using a JWT token and checks the user's **role**
3. It checks the user's **rate limit** — if they've sent too many requests in the last minute, they get a friendly 429 error
4. The gateway forwards the request to the **LiteLLM Proxy** (port 4000), which picks the right vLLM server
5. LiteLLM routes to the correct **vLLM instance** based on the model alias in the request
6. The vLLM server runs the model on GPU and streams the response back
7. The gateway **logs an audit event** (who asked what, when, how many tokens, how long it took)
8. The response goes back to the user

The whole thing is stateless from the gateway's perspective — you can run multiple gateway instances behind a load balancer to scale horizontally.

---

## 2. How vLLM Works — the Core Technology

vLLM is an open-source library for serving LLMs at high throughput. It is the same technology that powers many commercial AI APIs. Here is what makes it special:

### PagedAttention — the Memory Trick That Makes vLLM Fast

Every LLM request uses something called a **KV cache** (Key-Value cache). Think of it as the model's short-term memory for the current conversation. Without good management, this cache wastes a lot of GPU memory — fragments of unused memory pile up between requests.

vLLM solves this with **PagedAttention**: it manages the KV cache the same way an operating system manages RAM — in fixed-size pages that can be allocated, shared and freed dynamically. This means:

- **GPU memory is never wasted** on reserved-but-unused cache space
- **Multiple requests share cache pages** when they have identical prompt prefixes (common with system prompts)
- **Throughput increases 2–24×** compared to naive serving

### Continuous Batching

A traditional API server processes one request at a time. vLLM uses **continuous batching**: while it is in the middle of generating tokens for Request A, it starts processing Request B in the same forward pass. New requests are slotted in dynamically without waiting for the current batch to finish.

For an enterprise platform with dozens of concurrent users, this is the difference between acceptable latency and unacceptable latency.

### OpenAI-Compatible API

vLLM exposes the **exact same HTTP API as OpenAI**. This means any code that works with `openai.ChatCompletion.create(...)` works with vLLM with no changes — just point the `base_url` at your vLLM server instead.

```python
# This works with both OpenAI and vLLM:
from openai import OpenAI

client = OpenAI(
    base_url="http://your-vllm-server:8000/v1",
    api_key="not-needed-for-local"
)

response = client.chat.completions.create(
    model="general",        # the alias you gave vLLM with --served-model-name
    messages=[{"role": "user", "content": "Summarise this report..."}]
)
```

### The Four Models This Platform Serves

| Alias | Model | VRAM | Best for |
|---|---|---|---|
| `general` | Qwen/Qwen2.5-7B-Instruct | ~16 GB | General writing, Q&A, all departments |
| `code` | Qwen/Qwen2.5-Coder-7B-Instruct | ~16 GB | Code review, generation, debugging |
| `fast` | Qwen/Qwen2.5-1.5B-Instruct | ~4 GB | Quick responses, simple tasks, high volume |
| `analysis` | mistralai/Mistral-7B-Instruct-v0.3 | ~16 GB | Long documents, detailed analysis |

Each model runs in its own vLLM instance so they do not interfere with each other's memory. On a single-GPU setup you would run just one model; on a multi-GPU setup you can run all four simultaneously.

---

## 3. How LiteLLM Fits In — Routing and Governance

LiteLLM sits between the gateway and the vLLM servers. Think of it as a **smart traffic director** for AI requests.

<img src="docs/images/deployment.svg" alt="Kubernetes Deployment" width="100%" />

**What LiteLLM does for you:**

### Model Routing by Alias
Your users say `model: "code"` in their request. They do not need to know the vLLM server's IP address, port or model ID. LiteLLM translates `"code"` → `http://vllm-code:8001/v1` → `Qwen/Qwen2.5-Coder-7B-Instruct`. If you migrate to a newer model next month, you change one line in `litellm/config.yaml` — no code changes.

### Load Balancing
If you run two `general` model instances (for redundancy), LiteLLM automatically distributes requests between them using a "least-busy" strategy.

### Automatic Fallbacks
If the `code` model server goes down, LiteLLM can automatically retry on `general`. Your users see a slight quality degradation but no error.

### Response Caching
LiteLLM uses Redis to cache responses. If 50 developers ask the same question (common with documentation lookups), only the first request hits the GPU — the rest are served from cache in milliseconds.

### Usage Tracking
Every request is logged to a PostgreSQL database with token counts, latency and model used. This gives you a full picture of AI usage across the enterprise — who is using it, how much it costs, which departments are heaviest users.

---

## 4. The API Gateway — Auth, RBAC and Audit

The FastAPI gateway is the front door to the entire platform. It handles three things that LiteLLM and vLLM do not handle themselves:

### Authentication — JWT Tokens

Every request must include a **JSON Web Token (JWT)** in the `Authorization: Bearer <token>` header. Getting a token is simple:

```bash
curl -X POST http://localhost:8080/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{
    "username": "alice",
    "password": "enterprise123",
    "role": "developer",
    "department": "engineering"
  }'
```

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "expires_in": 28800,
  "role": "developer",
  "allowed_models": ["code", "general", "fast"]
}
```

The token lasts 8 hours — long enough for a working day, short enough that a leaked token does not cause lasting damage.

### RBAC — Role-Based Access Control

Each role has pre-defined limits built into the gateway:

| Role | Requests/min | Max tokens | Allowed models |
|---|---|---|---|
| `developer` | 60 | 4,096 | code, general, fast |
| `engineer` | 60 | 4,096 | code, general, fast |
| `executive` | 20 | 8,192 | analysis, general |
| `hr` | 30 | 4,096 | general, fast |
| `maintenance` | 30 | 4,096 | general, fast |
| `logistics` | 30 | 4,096 | general, fast |
| `admin` | 200 | 8,192 | all models |

If a user asks for a model they're not allowed to use, they get a clear error message explaining which models are available to their role.

### Audit Logging

Every request is logged as a structured JSON event:

```json
{
  "event_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "timestamp": "2024-11-07T14:32:11.432Z",
  "user_id": "alice-001",
  "username": "alice",
  "role": "developer",
  "department": "engineering",
  "model_requested": "code",
  "model_served": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "prompt_tokens": 142,
  "completion_tokens": 387,
  "latency_ms": 1240,
  "status_code": 200,
  "error_message": null
}
```

This audit log feeds into your SIEM, compliance system or simply lets you answer the question: *"Who asked the AI what, and when?"*

---

## 5. Data Contracts — What Every API Call Looks Like

A **data contract** is a formal agreement about the shape of data flowing between services. In this platform, all contracts are defined as [Pydantic](https://docs.pydantic.dev/) models in `contracts/schemas.py`. Every field has a type, a validation rule, and a description.

### Sending a Chat Request

```python
import requests

# 1. Get a token
token_resp = requests.post("http://localhost:8080/v1/auth/token", json={
    "username": "alice",
    "password": "enterprise123",
    "role": "developer",
    "department": "engineering"
})
token = token_resp.json()["access_token"]

# 2. Send a chat request
response = requests.post(
    "http://localhost:8080/v1/chat",
    headers={"Authorization": f"Bearer {token}"},
    json={
        "model": "code",
        "messages": [
            {"role": "system", "content": "You are a senior code reviewer."},
            {"role": "user",   "content": "Review this Python function for bugs..."}
        ],
        "max_tokens": 512,
        "temperature": 0.3
    }
)
print(response.json())
```

### The Response Shape

```json
{
  "id": "chatcmpl-abc123",
  "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "content": "I found 2 issues in your function...",
  "usage": {
    "prompt_tokens": 142,
    "completion_tokens": 387,
    "total_tokens": 529
  },
  "latency_ms": 1240.3,
  "served_by": "vllm-code:8001"
}
```

The `served_by` field tells you exactly which vLLM instance handled the request — useful for debugging latency spikes.

---

## 6. Department Use Cases and Examples

Each department has a ready-to-run example script in the `examples/` directory.

### 👨‍💻 Developers — `examples/code_review.py`

```python
# Review a Python function
review = review_code(
    token,
    code_snippet="""
def calculate_discount(price, discount_pct):
    return price - discount_pct / 100
""",
    language="python"
)
# → "Line 2: Incorrect formula. This calculates price − 0.01×pct, not
#    a percentage discount. Correct: price * (1 − discount_pct / 100)"
```

**Other developer use cases:**
- Generate pytest unit tests from a function signature
- Explain a cryptic error message in plain English
- Write a NumPy docstring for an undocumented function
- Review a SQL query for N+1 problems

### 🔧 Engineers — `examples/code_review.py`

Same script as developers, but engineers also use `general` for architecture Q&A:
- "What are the trade-offs between Kafka and RabbitMQ for our event pipeline?"
- "Design a database schema for a multi-tenant SaaS application"
- "Explain the CAP theorem to a junior engineer"

### 📊 Executives — `examples/executive_briefing.py`

```python
# Translate engineer-speak to business language
business_version = translate_technical_to_business(
    token,
    technical_explanation="""
We refactored the monolith into microservices with Kubernetes orchestration,
implemented circuit breakers using Hystrix, and migrated state to CRDTs
for eventual consistency in our distributed cache layer.
"""
)
# → "We rebuilt our core software into smaller, independent pieces that can
#    each be updated and scaled without affecting the others. We also added
#    automatic error recovery so that if one part of the system has a problem,
#    the rest keep working. This makes the system more reliable and cheaper
#    to run as the company grows."
```

**Other executive use cases:**
- Summarise a 40-page engineering report into 5 board-ready bullets
- Generate a quarterly AI platform usage report
- Draft a strategic rationale for an infrastructure investment

### 👥 HR — `examples/hr_assistant.py`

```python
# Generate a job description
jd = generate_job_description(
    token,
    job_title="Senior Machine Learning Engineer",
    department="AI Platform",
    requirements_list=["Python", "PyTorch", "LLM fine-tuning", "Kubernetes"]
)
# → Full 300-word job description with responsibilities, requirements,
#    nice-to-haves, and company culture section
```

**Other HR use cases:**
- Draft a remote work policy update
- Create behavioural interview questions for a specific role
- Write a 30-60-90 day onboarding plan
- Summarise a stack of performance review notes

### 🛠️ Maintenance & Operations — `examples/maintenance_ops.py`

```python
# Analyse an incident
report = analyze_incident(
    token,
    incident_description="Primary database offline for 23 minutes due to full /var/log partition",
    system_name="PostgreSQL primary (db-prod-01)"
)
# → Structured post-incident report with root cause, timeline,
#    remediation steps, and action items
```

**Other maintenance use cases:**
- Generate a runbook for restarting a service cluster
- Get step-by-step troubleshooting for equipment symptoms
- Write a shift handover report
- Classify and prioritise a backlog of maintenance tickets

### 🚚 Logistics — `examples/logistics_ops.py`

```python
# Draft a supplier escalation email
email = draft_supplier_email(
    token,
    supplier_name="FastParts Ltd",
    issue_description="Third consecutive missed delivery window for critical components",
    urgency="high"
)
# → Professional escalation email with tone calibrated to urgency level
```

**Other logistics use cases:**
- Analyse the downstream impact of a shipment delay
- Summarise customs documentation key points
- Generate a weekly exception report from raw data
- Classify incoming shipment status updates by priority

---

## 7. Quickstart — Running Locally in 10 Minutes

### What you need

- Docker and Docker Compose installed
- For the full GPU stack: an NVIDIA GPU with ≥ 16 GB VRAM and the NVIDIA Container Toolkit
- For a CPU-only demo: just Docker (uses dev override, no model downloads)

### Step 1 — Copy and fill in the environment file

```bash
git clone https://github.com/manuelbomi/Enterprise-vLLM-AI-Platform.git
cd Enterprise-vLLM-AI-Platform
cp .env.example .env
```

Open `.env` and change at minimum:
- `JWT_SECRET_KEY` — any long random string (e.g. `openssl rand -hex 32`)
- `HUGGING_FACE_HUB_TOKEN` — your HuggingFace token (free, needed to download models)

### Step 2 — Start the dev stack (no GPU required)

```bash
# Dev mode: only gateway, LiteLLM proxy, Redis, Postgres, and the frontend.
# The vLLM model servers are not started (no GPU needed for the demo UI).
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

### Step 3 — Open the web UI

Go to **http://localhost** in your browser. You'll see the Enterprise AI Platform dashboard.

Select a role, pick a quick prompt and hit Send. The UI demo mode simulates responses locally — no GPU needed to explore the interface.

### Step 4 — Get an API token and test the gateway

```bash
# Get a token
curl -s -X POST http://localhost:8080/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","password":"enterprise123","role":"developer","department":"engineering"}' \
  | python -m json.tool

# Check platform health
curl http://localhost:8080/health
```

### Step 5 — Start the full GPU stack

If you have a GPU, start the vLLM model servers:

```bash
docker compose up -d
```

The first start downloads model weights from HuggingFace (~15 GB per 7B model). This takes 10–30 minutes depending on your internet connection. Subsequent starts are fast because the weights are cached in a Docker volume.

Watch the startup:
```bash
docker compose logs -f vllm-general
# Wait for: "Application startup complete" in the logs
```

Then run a live inference test:
```bash
export TOKEN=$(curl -s -X POST http://localhost:8080/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"enterprise123","role":"developer","department":"engineering"}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

curl -s -X POST http://localhost:8080/v1/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "code",
    "messages": [{"role":"user","content":"Write a Python function that checks if a string is a palindrome."}],
    "max_tokens": 256
  }' | python -m json.tool
```

---

## 8. Full Production Deployment

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the complete guide. Here is the summary.

### Docker Compose (single server, development or small teams)

```bash
docker compose up -d
```

All services run on one machine. Good for teams up to ~50 concurrent users.

### Kubernetes (recommended for production)

```bash
# 1. Create namespace
kubectl create namespace enterprise-ai

# 2. Create secrets
kubectl create secret generic ai-platform-secrets \
  --from-env-file=.env \
  -n enterprise-ai

# 3. Apply GPU node label to your GPU nodes
kubectl label node <your-gpu-node> workload=gpu

# 4. Deploy
kubectl apply -f k8s/ -n enterprise-ai

# 5. Check status
kubectl get pods -n enterprise-ai
```

### Hardware sizing guide

| Team size | Concurrent users | Recommended setup |
|---|---|---|
| Small team (< 20) | 1–5 | 1× A10G (24 GB) running `general` + `fast` |
| Mid-size (20–100) | 5–20 | 2× A100 (40 GB) running all 4 models |
| Large enterprise (100+) | 20–100+ | 4× A100 or H100, Kubernetes with HPA |

### Single-GPU quick-start

If you only have one GPU, run just the `fast` model (1.5B, fits in 4 GB VRAM):

```bash
bash vllm/start_server.sh Qwen/Qwen2.5-1.5B-Instruct 8000 fast
```

Then update `litellm/config.yaml` to point all model aliases at this single server.

---

## 9. Monitoring and Observability

### Prometheus + Grafana

The platform ships with Prometheus scraping metrics from every component and Grafana for dashboards.

Access Grafana at **http://localhost:3000** (default password in `.env`).

**Key metrics to watch:**

| Metric | What it means | Alert threshold |
|---|---|---|
| `http_requests_total{status=~"5.."}` | Error rate | > 5% over 5 min |
| `http_request_duration_seconds{quantile="0.95"}` | P95 latency | > 10 seconds |
| `gpu_memory_used_bytes` | GPU memory pressure | > 90% |
| `litellm_requests_total` | Total LLM requests | — |
| `rate_limit_rejections_total` | Users hitting limits | > 100/min |

### Audit Log

Every inference request is appended to `audit.log` as a JSON line. Query it with standard tools:

```bash
# How many requests today?
grep "2024-11-07" audit.log | wc -l

# Which department used the most tokens this week?
cat audit.log | python -c "
import sys, json, collections
dept = collections.Counter()
for line in sys.stdin:
    r = json.loads(line)
    dept[r['department']] += r['completion_tokens']
for d, t in dept.most_common(): print(f'{d}: {t:,} tokens')
"

# Any errors in the last hour?
cat audit.log | python -c "
import sys, json
for line in sys.stdin:
    r = json.loads(line)
    if r.get('error_message'): print(json.dumps(r, indent=2))
"
```

---

## 10. The gRPC API — High-Throughput Internal Services

The platform also exposes a **gRPC endpoint** (port 50051) for high-throughput, low-latency internal service-to-service calls.

**When to use gRPC instead of REST:**
- You are building a backend service that calls the AI platform thousands of times per minute
- You need streaming responses with very low overhead
- You are working in a service mesh (Istio, Linkerd) that natively handles gRPC

**Example Python gRPC client:**

```python
# Install: pip install grpcio grpcio-tools
# Generate client code first (see grpc/inference.proto):
# python -m grpc_tools.protoc -I./grpc --python_out=./grpc --grpc_python_out=./grpc ./grpc/inference.proto

import grpc
import grpc.inference_pb2 as pb2
import grpc.inference_pb2_grpc as pb2_grpc

channel = grpc.insecure_channel('localhost:50051')
stub    = pb2_grpc.InferenceServiceStub(channel)

request = pb2.ChatRequest(
    request_id="req-001",
    user_id="alice-001",
    role="developer",
    model="code",
    messages=[pb2.Message(role="user", content="Explain async/await in Python")],
    max_tokens=256,
    temperature=0.7,
)

response = stub.Chat(request)
print(response.content)
```

---

## 11. Security and Governance

### Checklist for Production

- [ ] Change `JWT_SECRET_KEY` to a random 64-character string — `openssl rand -hex 32`
- [ ] Change `LITELLM_MASTER_KEY` and `GF_SECURITY_ADMIN_PASSWORD` from defaults
- [ ] Enable TLS on the gateway (put it behind nginx or a cloud load balancer with HTTPS)
- [ ] Restrict `CORS_ORIGINS` to your internal domain only (e.g. `https://ai.yourcompany.com`)
- [ ] Put the vLLM servers on a private network — they should not be directly accessible
- [ ] Replace the demo password check in `gateway/main.py` with your real identity provider (LDAP, Okta, Azure AD)
- [ ] Set up network policies in Kubernetes so only the gateway can reach LiteLLM and only LiteLLM can reach vLLM
- [ ] Review the audit log regularly — look for unusual usage patterns
- [ ] Configure the Prometheus alert rules in `monitoring/alerts.yml` and wire them to PagerDuty or Slack

### Why Open-Weight Models Are Safer for Enterprise

When you send a request to OpenAI, your data travels to their servers, is processed there, and their data-handling policies apply. For many enterprise use cases this is fine, but for data that includes:

- **PII** (names, emails, national ID numbers)
- **PHI** (medical records, diagnoses)
- **Financial data** (salaries, revenue, M&A discussions)
- **Intellectual property** (source code, product roadmaps)

...you may not want that data leaving your infrastructure at all. With vLLM serving models on your own servers, **the data never leaves your network**.

---

## 12. Extending the Platform

### Adding a New Model

1. Add the model to `vllm/model_registry.yaml`
2. Add a new entry to `litellm/config.yaml` under `model_list`
3. Add a new vLLM service to `docker-compose.yml`
4. Update the allowed models for relevant roles in `gateway/auth.py`
5. Run `docker compose up -d --build`

### Adding a New Department Role

1. Add the role to `USER_ROLES` in `gateway/auth.py` with its rate limits and allowed models
2. Add a role button to `frontend/index.html`
3. Add example prompts for the new role in the `ROLES` JavaScript object in `frontend/index.html`
4. Create `examples/<department>_ops.py` following the pattern of existing examples

### Switching to a Larger Model

Replace `Qwen/Qwen2.5-7B-Instruct` with `Qwen/Qwen2.5-72B-Instruct` in `docker-compose.yml` and `vllm/model_registry.yaml`. You will need a GPU with ≥ 80 GB VRAM (or run with `--tensor-parallel-size 4` across four 24 GB GPUs).

---

## 13. How the Gateway Decides Which Model to Use — Routing Strategies

When a request arrives at the gateway, something has to decide which model processes it. There are four distinct strategies — from the simplest to the most sophisticated. This platform ships with the first two and is designed so you can add the others incrementally.

---

### Strategy 1 — Explicit Selection (the default)

The user (or the calling application) names the model directly in the request:

```python
response = requests.post("/v1/chat", json={
    "model": "code",          # the application says exactly what it wants
    "messages": [{"role": "user", "content": "Review this function..."}]
})
```

The gateway validates that the user's role permits that model, then forwards it. If validation fails, the request is rejected immediately with a clear error — the GPU never sees it.

**How it works in code** (`gateway/main.py`):
```python
if model_to_use not in USER_ROLES[user.role]["allowed_models"]:
    raise HTTPException(403, f"Role '{user.role}' cannot access model '{model_to_use}'")
```

| Pros | Cons |
|---|---|
| Completely predictable — same input always goes to same model | The developer must know which model to pick |
| Easy to audit — no inference logic to explain | Friction for end users who do not know model names |
| Zero added latency | A wrong choice (e.g. sending docs to `fast`) gives worse results |
| Works with every tool that speaks the OpenAI API | Each department needs documentation on which model to use |

**Best for:** internal developer tools, API integrations where the calling service knows exactly what it needs.

---

### Strategy 2 — Automatic Keyword Inference (what `model="auto"` does)

Send `model: "auto"` and the gateway reads your prompt to pick the best model for you. This is the new feature added in this update — it lives in `infer_model()` in `gateway/main.py`.

```python
response = requests.post("/v1/chat", json={
    "model": "auto",          # let the gateway decide
    "messages": [{"role": "user", "content": "Debug this Python traceback..."}]
})
# Gateway detects "traceback", "debug", "Python" → routes to "code" model
# Response includes: "model": "code", so the caller learns what was chosen
```

**How the decision is made** (priority order):

```
Prompt arrives with model="auto"
         │
         ▼
1. Count CODE keywords ("def ", "bug", "traceback", "sql", ...)
   Two or more hits AND "code" is in the user's allowed models?
   → Route to "code"
         │
         ▼
2. Count ANALYSIS keywords ("summarise", "evaluate", "report", ...)
   One or more hits AND "analysis" is allowed?
   OR prompt is very long (> 600 chars)?
   → Route to "analysis"
         │
         ▼
3. Is the prompt very short (< 80 chars)?
   AND "fast" is allowed?
   → Route to "fast" (simple question, big model is overkill)
         │
         ▼
4. Use the role's default model
   developer/engineer → "code"
   executive          → "analysis"
   hr/maintenance/logistics → "general"
         │
         ▼
5. Fall back to the first model in the user's allowed list
```

The chosen model and the reason are both recorded in the audit log:
```json
{
  "model_requested": "auto (auto: 3 code keywords detected)",
  "model_served": "Qwen/Qwen2.5-Coder-7B-Instruct"
}
```

| Pros | Cons |
|---|---|
| Zero friction for users — no need to know model names | Keyword matching can be wrong (a poem about bugs goes to "code") |
| Saves GPU time — short questions hit the fast model automatically | Rule logic must be maintained as new models are added |
| Fully auditable — the reason is logged with every request | Does not understand context or domain-specific vocabulary |
| No extra infrastructure — runs in-process, adds < 1 ms latency | A single keyword can mislead it ("review this policy" → analysis, not code) |

**Best for:** end-user chat interfaces, HR tools, executive dashboards where users should not have to think about model names.

---

### Strategy 3 — Semantic Routing (embedding-based, not yet built in)

Instead of matching keywords, run a tiny **embedding model** (~80 MB) to measure how similar the user's prompt is to a short description of each model's specialty. The model whose description is most similar wins.

```python
from sentence_transformers import SentenceTransformer, util

router = SentenceTransformer("all-MiniLM-L6-v2")   # 80 MB, loads once at startup

MODEL_DESCRIPTIONS = {
    "code":     "code review debugging programming software development tests",
    "analysis": "summarise documents reports executive briefing analysis evaluation",
    "fast":     "quick simple short answer lookup basic question",
    "general":  "writing email policy HR logistics operations general purpose",
}

def semantic_route(prompt: str, allowed_models: list[str]) -> str:
    prompt_vec = router.encode(prompt)
    scores = {
        model: util.cos_sim(prompt_vec, router.encode(desc)).item()
        for model, desc in MODEL_DESCRIPTIONS.items()
        if model in allowed_models
    }
    return max(scores, key=scores.get)
```

**To add this to the platform:** replace the `infer_model()` call in `gateway/main.py` with `semantic_route()`. Add `sentence-transformers` to `gateway/requirements.txt`. The router model loads once at startup via the `lifespan()` function.

| Pros | Cons |
|---|---|
| Understands meaning, not just words — "debug this crash" and "traceback analysis" both go to "code" | Adds ~80 MB to the container image |
| Handles new phrasings without updating keyword lists | First request is slow while the router model warms up (~0.5 s) |
| Works across languages — a French prompt routes correctly | Adds ~5 ms latency per request (embedding the prompt) |
| A single function, no keyword maintenance | Still based on similarity to descriptions you write — garbage descriptions → garbage routing |

**Best for:** multilingual deployments, platforms where end-user vocabulary is unpredictable.

---

### Strategy 4 — LLM-Based Meta-Routing (the most capable, the most expensive)

Use a small fast LLM to read the prompt and decide which model to use. The router LLM outputs a structured JSON decision:

```python
async def llm_route(prompt: str, allowed_models: list[str]) -> str:
    system = f"""
    You are a routing assistant. Given a user prompt, choose the best model from: {allowed_models}.
    Respond with a single JSON object: {{"model": "<choice>", "reason": "<one sentence>"}}
    """
    result = await call_fast_model(messages=[
        {"role": "system", "content": system},
        {"role": "user",   "content": prompt}
    ])
    return json.loads(result)["model"]
```

| Pros | Cons |
|---|---|
| Most intelligent — understands nuance, context and ambiguity | You need an LLM to route to an LLM — costs tokens on every request |
| Can reason about multi-part requests | Adds latency equal to a full fast-model inference (~200–500 ms) |
| Can explain its routing decision in plain language | Non-deterministic — the same prompt may route differently on different days |
| Easily extended to route between dozens of specialist models | More failure points — the router itself can fail or hallucinate |

**Best for:** very large platforms with many specialist models where the routing decision is complex and high-stakes (e.g., medical, legal, financial).

---

### Which Routing Strategy Should You Use?

```
Is this a machine-to-machine API call where the calling service knows exactly what it needs?
  └─ YES → Strategy 1: Explicit. Simple, predictable, zero overhead.

Is this a human-facing chat interface where users should not think about model names?
  └─ YES → Strategy 2: Keyword auto-routing. Fast, free, good enough for most cases.
              └─ Are users multilingual or phrasing things in unpredictable ways?
                   └─ YES → Strategy 3: Semantic routing. Worth the 5 ms and 80 MB.

Do you have 10+ specialist models where the routing choice matters a great deal?
  └─ YES → Strategy 4: LLM meta-routing. Accept the cost and latency as a trade-off for accuracy.
```

The platform uses **Strategy 1 by default** (explicit model in the request) and **Strategy 2 when `model="auto"`** is passed. Strategies 3 and 4 can be dropped in by replacing the `infer_model()` call in `gateway/main.py`.

---

## 14. Rate Limiting — How the Platform Controls Usage

Rate limiting is how the platform prevents any single user from consuming all the GPU capacity, accidentally or intentionally. Without it, one user running a batch job could make the platform unresponsive for everyone else.

There are several ways to implement rate limiting. Here is how they compare, and what this platform uses.

---

### Approach 1 — Sliding Window (what this platform uses)

Track each user's request timestamps in a time window that slides forward with time. At any moment, count how many requests fall within the last N seconds. If the count exceeds the limit, reject the request.

**How it works in code** (`gateway/rate_limiter.py`):

```python
from collections import deque
import threading, time

class RateLimiter:
    def __init__(self):
        self._windows: dict[str, deque] = {}   # user_id → timestamps
        self._lock = threading.Lock()

    def check_rate_limit(self, user_id: str, role: str):
        limit = USER_ROLES[role]["requests_per_minute"]
        now   = time.monotonic()
        cutoff = now - 60.0            # only keep the last 60 seconds

        with self._lock:
            window = self._windows.setdefault(user_id, deque())

            # Remove timestamps older than the window
            while window and window[0] < cutoff:
                window.popleft()

            if len(window) >= limit:
                raise HTTPException(429, "Rate limit exceeded")

            window.append(now)         # record this request
```

**Visual example** (limit = 3 requests per minute):

```
Time →   0s    10s   20s   30s   40s   50s   60s   70s   80s
Req:     [R1]  [R2]  [R3]  [R4?]       [R5?]
         ✓     ✓     ✓    REJECT!       ✓ (R1 expired)
                           window full  window now has R2,R3 only
```

| Pros | Cons |
|---|---|
| Smooth — no sudden quota resets at the top of the minute | Each user needs a deque in memory (~100 bytes per active user) |
| Accurate — burst protection works in real time | Memory grows with the number of active users |
| Simple code, easy to understand and audit | In a multi-process deployment, each worker has its own counter — a user can exceed the limit by factor N if there are N workers |
| No external dependencies — works in a single process | |

**The multi-process problem:** this platform runs 4 uvicorn workers per gateway pod. A user with a 30 req/min limit could send 30 to each worker = 120 total. For strict enforcement across workers, use Redis (see Approach 3 below).

---

### Approach 2 — Fixed Window

Divide time into fixed buckets (e.g., one per minute). Each user gets N requests per bucket. The counter resets hard at the start of each new bucket.

```python
def check_fixed_window(user_id: str, limit: int) -> bool:
    bucket = int(time.time() // 60)   # current minute number
    key    = f"{user_id}:{bucket}"
    count  = cache.get(key, 0) + 1
    cache[key] = count
    return count <= limit
```

**The thundering-herd problem:**

```
  :59   User sends 30 requests → allowed (bucket N, count 30)
  :00   Bucket resets → User sends 30 more → allowed (bucket N+1, count 30)
  Result: 60 requests in 2 seconds — twice the intended limit
```

| Pros | Cons |
|---|---|
| Very simple to implement | Burst problem at the boundary — 2× the limit is possible in 2 seconds |
| Predictable reset times (users know when their quota refills) | Unfair to users who spread requests evenly |
| Works well with Redis `INCR` and `EXPIRE` | |

**Best for:** billing systems where users need a predictable monthly quota (e.g. "10,000 requests per month") rather than a throughput limit.

---

### Approach 3 — Token Bucket

Each user has a "bucket" that fills with tokens at a steady rate. Each request costs one token. If the bucket is empty, the request is queued or rejected. The bucket has a maximum capacity, which limits burst size.

```
Fill rate: 1 token every 2 seconds (= 30 tokens/min)
Max capacity: 10 tokens (burst of 10, then smooth rate)

Time →   0s         Bucket: 10/10 (full)
         10 requests → Bucket: 0/10
         0–20s       → Refills to 10/10 (10 tokens × 1 token/2s)
         1 request    → Bucket: 9/10
```

| Pros | Cons |
|---|---|
| Naturally handles bursty traffic — allows short bursts then enforces average rate | Slightly more complex state: need to track both token count and last refill time |
| Rate is smooth, not choppy | Burst capacity must be tuned carefully — too high and it doesn't protect, too low and it frustrates legitimate users |
| Widely used in network equipment (routers use this) | |

**Best for:** background jobs that naturally burst then go quiet (e.g. a batch script that sends 20 requests on startup, then one every few minutes).

---

### Approach 4 — Distributed Rate Limiting with Redis

For a production deployment with multiple gateway instances or pods, local in-memory counters are insufficient — each pod keeps its own count. The fix is to centralise the counter in **Redis**, which supports atomic increment operations.

```python
import redis

r = redis.Redis.from_url("redis://redis:6379/0")

def check_rate_limit_redis(user_id: str, limit: int) -> bool:
    key    = f"ratelimit:{user_id}"
    pipe   = r.pipeline()
    now    = time.time()
    cutoff = now - 60.0

    # Atomic sliding window using a sorted set
    pipe.zremrangebyscore(key, 0, cutoff)        # remove old entries
    pipe.zadd(key, {str(now): now})              # add current timestamp
    pipe.zcard(key)                              # count entries in window
    pipe.expire(key, 120)                        # auto-clean after 2 minutes
    _, _, count, _ = pipe.execute()

    return count <= limit
```

This uses a **Redis sorted set** where each member is a request timestamp and the score is the same timestamp. The `zremrangebyscore` call prunes stale entries atomically before counting.

| Pros | Cons |
|---|---|
| Works correctly across multiple gateway instances and pods | Requires Redis (already in this platform's docker-compose) |
| A single source of truth — rate limit is global, not per-pod | Each request makes a Redis round-trip (~1–2 ms on a local network) |
| Redis pipelines make the multi-step operation atomic | Redis becomes a dependency — if it goes down, rate limiting breaks (fail-open vs fail-closed policy needed) |
| Scales to hundreds of gateway pods with no code change | |

**This is the production-ready upgrade path.** The platform already includes Redis in `docker-compose.yml`. To enable it: replace the `deque`-based `RateLimiter` class in `gateway/rate_limiter.py` with the Redis implementation above and add `redis` to `gateway/requirements.txt`.

---

### Approach 5 — API Gateway / Service Mesh Rate Limiting

Offload rate limiting entirely to the infrastructure layer: a cloud API gateway (AWS API Gateway, Kong, Nginx Plus) or a service mesh (Istio, Envoy) handles it before the request reaches your application code.

```yaml
# Kong example: 30 req/min per consumer
plugins:
  - name: rate-limiting
    config:
      minute: 30
      policy: local          # or "redis" for distributed
      limit_by: consumer     # or "ip", "header"
```

| Pros | Cons |
|---|---|
| Zero application code — rate limiting is infrastructure config | Requires Kong, Envoy, Istio or a cloud gateway (more ops complexity) |
| Works identically for every service behind the gateway | Less flexible — harder to do role-based limits in YAML config |
| Battle-tested at massive scale (millions of requests/second) | Debugging is harder — the rejection happens before your logs |
| Rate limit state shared automatically across all instances | |

**Best for:** very large-scale deployments where you are already running Istio or Kong, and you want one consistent rate-limiting policy across all your microservices.

---

### Which Approach Should You Use?

| Scenario | Recommendation |
|---|---|
| Single-server deployment or development | **Approach 1** (sliding window, in memory) — already built in |
| Multi-pod Kubernetes deployment | **Approach 4** (Redis sliding window) — upgrade from Approach 1 |
| Need predictable monthly quota per user | **Approach 2** (fixed window) with Redis |
| Background batch jobs with bursty traffic | **Approach 3** (token bucket) |
| Already running Istio / Kong | **Approach 5** (infrastructure layer) |

> The current platform uses **Approach 1** (in-memory sliding window). It is correct for a single gateway process and correct for the demo. For production Kubernetes with multiple replicas, upgrade to **Approach 4** — the Redis infrastructure is already in `docker-compose.yml`, so it is a one-file code change.

---

## 15. Repository Layout

```
Enterprise-vLLM-AI-Platform/
│
├── gateway/                   ← FastAPI web service (the front door)
│   ├── main.py                  ← API endpoints: /v1/chat, /v1/auth/token, /health
│   ├── auth.py                  ← JWT authentication and role-based access control
│   ├── rate_limiter.py          ← Per-user, per-role request rate limiting
│   ├── audit.py                 ← Structured JSON audit logging
│   └── Dockerfile
│
├── contracts/                 ← Pydantic data contracts (request/response shapes)
│   └── schemas.py               ← ChatRequest, ChatResponse, TokenRequest, etc.
│
├── litellm/                   ← LiteLLM routing proxy configuration
│   └── config.yaml              ← Model aliases, backends, fallbacks, caching
│
├── vllm/                      ← vLLM serving configuration and scripts
│   ├── model_registry.yaml      ← Catalog of all served models with hardware requirements
│   └── start_server.sh          ← Script to start any vLLM instance
│
├── grpc/                      ← gRPC inference API (for high-throughput internal use)
│   ├── inference.proto          ← Service definition (source of truth for all clients)
│   ├── server.py                ← gRPC server implementation
│   └── Dockerfile
│
├── examples/                  ← One script per department showing real use cases
│   ├── hr_assistant.py
│   ├── code_review.py
│   ├── executive_briefing.py
│   ├── maintenance_ops.py
│   └── logistics_ops.py
│
├── monitoring/                ← Prometheus + alerting configuration
│   ├── prometheus.yml
│   └── alerts.yml
│
├── frontend/                  ← Web dashboard (served by nginx)
│   └── index.html               ← Role-aware chat UI with live metrics panel
│
├── tests/                     ← Unit tests
│   ├── test_schemas.py          ← Data contract validation tests
│   └── test_auth.py             ← Authentication and RBAC tests
│
├── docs/
│   ├── images/                  ← Architecture diagrams (SVG, render on GitHub)
│   │   ├── architecture.svg
│   │   ├── routing_flow.svg
│   │   ├── user_roles.svg
│   │   └── deployment.svg
│   ├── DEPLOYMENT.md            ← Full production deployment guide
│   └── API_REFERENCE.md         ← Complete API reference with examples
│
├── docker-compose.yml         ← Full production stack (all services)
├── docker-compose.dev.yml     ← Lightweight dev stack (no GPU required)
├── .env.example               ← All environment variables documented
└── .gitignore
```

---

## Why vLLM for Enterprise?

| Requirement | How This Platform Meets It |
|---|---|
| **Data stays on-prem** | All models run on your own GPUs; nothing goes to a third party |
| **Multiple departments, one platform** | RBAC ensures each role gets the right model and limits |
| **Cost predictability** | GPU costs are fixed; no per-token billing surprises |
| **High throughput** | vLLM's PagedAttention + continuous batching handles dozens of concurrent users |
| **Governance and audit** | Every request is logged with who, what, when and how many tokens |
| **Standard APIs** | OpenAI-compatible REST + gRPC; drop-in replacement for existing code |
| **Operational visibility** | Prometheus metrics + Grafana dashboards out of the box |
| **Extensibility** | Add new models, roles, or departments by editing config files |




---


### Thank you for reading

#### Please consider giving a star if you find the repo useful. Thank you.

---

### **AUTHOR'S BACKGROUND**
### Author's Name:  Emmanuel Oyekanlu
```
Skillset:   I have experience spanning several years in data science, enterprise AI architecture and solutions, developing scalable enterprise data pipelines,
enterprise solution architecture, architecting enterprise systems data and AI applications,
software and AI solution design and deployments, data engineering, industrial intelligent vision systems, high performance computing (GPU, CUDA), machine learning,
NLP, Agentic-AI and LLM applications as well as deploying scalable solutions (apps) on-prem and in the cloud.

I can be reached through: manuelbomi@yahoo.com

Website: https://www.emmanueloyekanlu.com/
Publications:  https://scholar.google.com/citations?user=S-jTMfkAAAAJ&hl=en
LinkedIn:  https://www.linkedin.com/in/emmanuel-oyekanlu-6ba98616
Github:  https://github.com/manuelbomi

```
[![Icons](https://skillicons.dev/icons?i=aws,azure,gcp,scala,mongodb,redis,cassandra,kafka,anaconda,matlab,nodejs,django,py,c,anaconda,git,github,mysql,docker,kubernetes&theme=dark)](https://skillicons.dev)

