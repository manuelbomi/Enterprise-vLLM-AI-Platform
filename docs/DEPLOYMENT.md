# Production Deployment Guide

This guide walks you through deploying the Enterprise vLLM AI Platform — from a quick local test on a single machine all the way to a production Kubernetes cluster.

---

## 1. Prerequisites

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| GPU | 1× NVIDIA GPU, 16 GB VRAM | 4× NVIDIA A100 / H100 80 GB |
| CPU | 8 cores | 32 cores |
| RAM | 32 GB | 128 GB |
| Disk | 500 GB SSD (models are large) | 2 TB NVMe |
| Network | 1 Gbps | 10 Gbps (for multi-node) |

> **Note:** You can run a single small model (Qwen2.5-1.5B) on a GPU with 8 GB VRAM for testing. The 7B models need 14–16 GB each.

### Software

- **Docker** 24+ and **Docker Compose** 2.20+
- **Python** 3.10 or 3.11 (for running example scripts)
- **NVIDIA Driver** 535+ and **CUDA** 12.1+ (verify with `nvidia-smi`)
- **NVIDIA Container Toolkit** — allows Docker containers to use the GPU
  ```bash
  # Install on Ubuntu:
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  sudo apt-get install -y nvidia-container-toolkit
  sudo systemctl restart docker
  ```
- **kubectl** and **helm** (for Kubernetes deployment only)

### Accounts and Tokens

- A **Hugging Face account** and an access token (free) — the models are downloaded from there
  - Get your token at: https://huggingface.co/settings/tokens
  - Accept the licence for each model on its Hugging Face page before downloading

---

## 2. Quick Start with Docker Compose

This gets the entire stack running on a single machine. Best for development, testing, or a single-team deployment.

**Step 1 — Clone the repository**
```bash
git clone https://github.com/manuelbomi/Enterprise-vLLM-AI-Platform.git
cd Enterprise-vLLM-AI-Platform
```

**Step 2 — Copy the environment file and fill in your secrets**
```bash
cp .env.example .env
nano .env   # or use any text editor
```

The important values to set:
```bash
HF_TOKEN=hf_your_token_here          # Your Hugging Face token
JWT_SECRET=change-this-to-a-long-random-string
GATEWAY_API_KEY=your-gateway-api-key
```

**Step 3 — Start the full stack**
```bash
docker compose up -d
```

This starts: Gateway (port 8080), LiteLLM Proxy (port 4000), all 4 vLLM servers, Prometheus (port 9090), Grafana (port 3000), Redis.

**Step 4 — Wait for models to load** (this takes a few minutes the first time — the models are downloading)
```bash
docker compose logs -f vllm-general
# Wait until you see: "Application startup complete"
```

**Step 5 — Test it**
```bash
curl -X POST http://localhost:8080/v1/chat \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "general", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## 3. Single-GPU Setup

If you only have one GPU, run one model at a time. Edit `.env`:

```bash
# Comment out models you don't want to run
ENABLE_VLLM_GENERAL=true
ENABLE_VLLM_CODE=false
ENABLE_VLLM_FAST=false
ENABLE_VLLM_ANALYSIS=false
```

Then start with the slim profile:
```bash
docker compose --profile single-gpu up -d
```

For the lightest possible test (8 GB VRAM), use the fast model only:
```bash
ENABLE_VLLM_FAST=true ENABLE_VLLM_GENERAL=false docker compose --profile single-gpu up -d
```

---

## 4. Multi-GPU Setup

If you have multiple GPUs, you can run several models in parallel or use tensor parallelism to run a single large model across multiple GPUs.

### Running multiple models on separate GPUs

Edit the `docker-compose.yml` to pin each vLLM container to a specific GPU:
```yaml
# vllm-general uses GPU 0
vllm-general:
  environment:
    - CUDA_VISIBLE_DEVICES=0

# vllm-code uses GPU 1
vllm-code:
  environment:
    - CUDA_VISIBLE_DEVICES=1
```

### Tensor parallelism (one large model across multiple GPUs)

For models larger than your single GPU's VRAM, split the model across GPUs:
```bash
# In vllm/start_server.sh, add --tensor-parallel-size
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 2 \   # uses GPU 0 and GPU 1 together
  --host 0.0.0.0 --port 8001
```

---

## 5. Kubernetes Deployment

For production, Kubernetes gives you automatic restarts, horizontal scaling, and rolling updates.

**Step 1 — Create the namespace**
```bash
kubectl create namespace enterprise-ai
```

**Step 2 — Create secrets** (replace the placeholder values)
```bash
kubectl create secret generic ai-platform-secrets \
  --namespace enterprise-ai \
  --from-literal=jwt-secret="your-long-random-secret" \
  --from-literal=hf-token="hf_your_token_here" \
  --from-literal=gateway-api-key="your-api-key"
```

**Step 3 — Apply the ConfigMap for LiteLLM routing**
```bash
kubectl apply -f k8s/litellm-configmap.yaml -n enterprise-ai
```

**Step 4 — Create the persistent volume for model storage**
```bash
kubectl apply -f k8s/model-pvc.yaml -n enterprise-ai
# Wait for the PVC to bind before continuing
kubectl get pvc -n enterprise-ai
```

**Step 5 — Deploy vLLM pods** (one per model)
```bash
kubectl apply -f k8s/vllm-general-deployment.yaml -n enterprise-ai
kubectl apply -f k8s/vllm-code-deployment.yaml -n enterprise-ai
kubectl apply -f k8s/vllm-fast-deployment.yaml -n enterprise-ai
kubectl apply -f k8s/vllm-analysis-deployment.yaml -n enterprise-ai
```

**Step 6 — Deploy LiteLLM and Gateway**
```bash
kubectl apply -f k8s/litellm-deployment.yaml -n enterprise-ai
kubectl apply -f k8s/gateway-deployment.yaml -n enterprise-ai
```

**Step 7 — Expose via Ingress**
```bash
kubectl apply -f k8s/ingress.yaml -n enterprise-ai
```

**Step 8 — Verify everything is running**
```bash
kubectl get pods -n enterprise-ai
# All pods should show STATUS=Running
```

---

## 6. GPU Node Requirements

| Model | Min VRAM | Recommended | Tensor Parallel Options |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct (fast) | 8 GB | 8 GB | 1 GPU only |
| Qwen2.5-7B-Instruct (general) | 14 GB | 16 GB | 1 or 2 GPUs |
| Qwen2.5-Coder-7B (code) | 14 GB | 16 GB | 1 or 2 GPUs |
| Mistral-7B-Instruct (analysis) | 14 GB | 16 GB | 1 or 2 GPUs |
| All 4 models simultaneously | 56 GB total | 4× 16 GB GPUs | — |

---

## 7. Scaling Guidelines

**When to scale the Gateway:**
- Gateway CPU usage consistently above 70%
- Request latency at the gateway (not inference) exceeds 100 ms
- Scale: increase `HPA_GATEWAY_MAX_REPLICAS` in `.env`

**When to scale LiteLLM:**
- LiteLLM queue depth (visible in Grafana) consistently above 10
- Routing latency above 50 ms
- Scale: increase `HPA_LITELLM_MAX_REPLICAS`

**When to scale vLLM:**
- vLLM GPU utilisation consistently above 90% (check Grafana)
- P95 inference latency above your SLO
- Option A: add a second replica of the same model (requires another GPU)
- Option B: increase `--max-num-seqs` in the vLLM startup command to process more batches

**Recommended HPA settings:**
```yaml
# Gateway
minReplicas: 2
maxReplicas: 8
targetCPUUtilizationPercentage: 70

# LiteLLM
minReplicas: 2
maxReplicas: 6
targetCPUUtilizationPercentage: 70
```

---

## 8. Security Checklist

Before going live, check every item here:

- [ ] **Change the JWT secret** in `.env` / Kubernetes secret — the default is not secret
- [ ] **Rotate the Gateway API key** — issue different keys to different teams
- [ ] **Enable TLS** on the Ingress — never serve the API over plain HTTP in production
- [ ] **Restrict network access** — vLLM and LiteLLM should only be reachable from within the cluster, not from the internet
- [ ] **Apply Kubernetes NetworkPolicies** — the `k8s/network-policy.yaml` file limits which pods can talk to which
- [ ] **Never put the HuggingFace token in git** — use Kubernetes secrets or a vault
- [ ] **Set token expiry** — JWT tokens expire after 24 hours by default; shorten this for sensitive environments
- [ ] **Enable audit logging** — it is on by default; verify the audit store is persisted (not just in-memory)
- [ ] **Review rate limits** — the defaults are reasonable but adjust them for your actual user base
- [ ] **Scan container images** — run `trivy image` on the gateway and litellm images before deploying

---

## 9. Monitoring Setup

**Accessing Grafana:**
- Docker Compose: `http://localhost:3000` (login: admin / admin — change this immediately)
- Kubernetes: `kubectl port-forward svc/grafana 3000:3000 -n enterprise-ai`

**Dashboards to import:**
- Dashboard ID `12486` — vLLM metrics (throughput, GPU utilisation, batch size)
- Dashboard ID `11074` — FastAPI / HTTP metrics (request rate, latency, errors)
- Dashboard ID `11835` — Redis metrics (cache hit rate, memory)

**Key metrics to watch:**

| Metric | What it means | Alert if |
|---|---|---|
| `vllm_gpu_cache_usage_perc` | % of GPU memory used for KV cache | > 90% |
| `vllm_num_requests_running` | Requests being processed right now | > max_num_seqs |
| `vllm_num_requests_waiting` | Requests waiting in queue | > 20 |
| `gateway_requests_total` | Total requests served | — |
| `gateway_request_duration_seconds` | End-to-end latency | P95 > 5s |
| `litellm_errors_total` | Failed model calls | > 1% of traffic |

---

## 10. Troubleshooting

**Problem:** `CUDA out of memory` when starting vLLM
- **Cause:** The model is too large for the GPU
- **Fix:** Reduce `--gpu-memory-utilization` from 0.90 to 0.80, or use `--max-model-len 2048` to limit context length, or switch to a smaller model

**Problem:** Gateway returns `401 Unauthorized`
- **Cause:** JWT token is missing, expired, or signed with the wrong secret
- **Fix:** Re-fetch a token from `/v1/auth/token`; check that `JWT_SECRET` in your `.env` matches what the gateway is using

**Problem:** Gateway returns `429 Too Many Requests`
- **Cause:** You have hit the per-role rate limit
- **Fix:** Wait for the window to reset (1 minute), or increase the limit for your role in `gateway/auth.py`

**Problem:** LiteLLM returns `Model not found`
- **Cause:** The model alias in your request does not match `litellm/config.yaml`
- **Fix:** Check the alias names in `litellm/config.yaml` and use one of: `general`, `code`, `fast`, `analysis`

**Problem:** Very slow first response after restart
- **Cause:** vLLM is JIT-compiling CUDA kernels on first use (normal)
- **Fix:** Send a warmup request right after the server starts; subsequent requests will be fast

**Problem:** Models not downloading (HuggingFace 403 error)
- **Cause:** Invalid token, or model licence not accepted
- **Fix:** Verify `HF_TOKEN` is set correctly; go to the model's HuggingFace page and click "Accept" on the licence

**Problem:** Pods crash-looping in Kubernetes (`CrashLoopBackOff`)
- **Cause:** Usually a missing secret or ConfigMap
- **Fix:** `kubectl describe pod <pod-name> -n enterprise-ai` — look at the Events section for the exact error

**Problem:** Redis connection errors from LiteLLM
- **Cause:** Redis is not reachable (wrong host/port, or Redis pod not ready)
- **Fix:** Check `REDIS_URL` in `.env`; verify Redis pod is running with `kubectl get pods`

**Problem:** High latency at peak load
- **Cause:** vLLM queue is backing up
- **Fix:** Add a second vLLM replica for the most-used model, or increase `--max-num-seqs`

**Problem:** `gRPC channel closed` errors
- **Cause:** gRPC connection timeout or server restarted
- **Fix:** gRPC clients must implement reconnect logic; the example in `grpc/server.py` does this automatically
