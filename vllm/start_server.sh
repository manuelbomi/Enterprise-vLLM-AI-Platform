#!/usr/bin/env bash
# =============================================================================
# start_server.sh — Launch a vLLM OpenAI-compatible inference server
# =============================================================================
#
# PURPOSE
# -------
# This script starts a single vLLM server instance for one model. In the
# Docker Compose stack each service (vllm-general, vllm-code, etc.) calls
# this script with its own MODEL_ID, PORT, and ALIAS arguments.
#
# You can also run it directly on a bare-metal GPU machine for testing.
#
# USAGE
# -----
#   ./start_server.sh <MODEL_ID> <PORT> <ALIAS>
#
#   MODEL_ID  HuggingFace model identifier, e.g. "Qwen/Qwen2.5-7B-Instruct"
#   PORT      TCP port for the HTTP server, e.g. 8000
#   ALIAS     Name clients use in the "model" field, e.g. "general"
#
# EXAMPLES
# --------
#   # Start the general-purpose model
#   ./start_server.sh Qwen/Qwen2.5-7B-Instruct 8000 general
#
#   # Start the code model on a different port
#   ./start_server.sh Qwen/Qwen2.5-Coder-7B-Instruct 8001 code
#
# OPTIONAL ENVIRONMENT VARIABLES
# -------------------------------
#   GPU_MEMORY_UTILIZATION  Fraction of VRAM for the KV cache (default: 0.90)
#   MAX_MODEL_LEN           Max tokens per request (default: 8192)
#   TENSOR_PARALLEL_SIZE    GPUs to split across (default: 1)
#   HF_TOKEN                HuggingFace token for gated models (e.g. Mistral)
# =============================================================================

set -euo pipefail  # Exit on error, undefined variables, and pipe failures

# =============================================================================
# ARGUMENT PARSING
# =============================================================================

# Print usage instructions and exit if arguments are wrong
if [[ $# -ne 3 ]]; then
    echo ""
    echo "ERROR: Wrong number of arguments."
    echo ""
    echo "Usage: $0 <MODEL_ID> <PORT> <ALIAS>"
    echo ""
    echo "  MODEL_ID   HuggingFace model path, e.g. Qwen/Qwen2.5-7B-Instruct"
    echo "  PORT       HTTP port to listen on, e.g. 8000"
    echo "  ALIAS      Model name clients send in API requests, e.g. general"
    echo ""
    echo "Example:"
    echo "  $0 Qwen/Qwen2.5-7B-Instruct 8000 general"
    echo ""
    exit 1
fi

# Assign positional arguments to named variables for clarity
MODEL_ID="$1"
PORT="$2"
ALIAS="$3"

echo "======================================================================"
echo "  Enterprise vLLM Server Launcher"
echo "======================================================================"
echo "  Model   : $MODEL_ID"
echo "  Alias   : $ALIAS"
echo "  Port    : $PORT"
echo "======================================================================"

# =============================================================================
# ENVIRONMENT CONFIGURATION
# =============================================================================
# Read tuning parameters from environment variables. If the variable is not
# set, the default value (after the :- ) is used. This lets docker-compose
# or Kubernetes inject different values per service without changing this script.

# What fraction of GPU VRAM to allocate for the KV cache (attention memory).
# 0.90 = 90%. The remaining 10% stays free for model weights and CUDA overhead.
# If you see CUDA OOM errors, lower this to 0.85.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# Maximum number of tokens (input + output combined) per request.
# Longer context = larger KV cache per request = fewer concurrent requests fit.
# Start conservative (8192) and increase only if users need longer documents.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

# Number of GPUs to split the model across using tensor parallelism.
# 1 = single GPU (most common). Use 2 or 4 for 13B+ models on multi-GPU nodes.
# Must be a divisor of the model's attention heads (usually 1, 2, 4, or 8).
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

# HuggingFace access token — required for gated models (e.g. Mistral v0.3).
# Set this in .env or as a Kubernetes secret; never hard-code it here.
HF_TOKEN="${HF_TOKEN:-}"

echo "Configuration:"
echo "  GPU_MEMORY_UTILIZATION : $GPU_MEMORY_UTILIZATION"
echo "  MAX_MODEL_LEN          : $MAX_MODEL_LEN"
echo "  TENSOR_PARALLEL_SIZE   : $TENSOR_PARALLEL_SIZE"
echo "  HF_TOKEN               : ${HF_TOKEN:+[set]}"
echo "  HF_TOKEN               : ${HF_TOKEN:-[not set — only needed for gated models]}"
echo ""

# If a HuggingFace token was provided, export it so the vLLM process
# can authenticate when downloading the model weights.
if [[ -n "$HF_TOKEN" ]]; then
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
    echo "HuggingFace authentication: ENABLED"
fi

# =============================================================================
# PRE-FLIGHT CHECKS
# =============================================================================
# Validate the environment before spending time downloading model weights.

echo ""
echo "Running pre-flight checks..."

# Check that nvidia-smi is reachable — if not, there is no CUDA GPU available
# and vLLM will fail to start. Catch this early with a clear error message.
if ! command -v nvidia-smi &>/dev/null; then
    echo ""
    echo "ERROR: nvidia-smi not found."
    echo "  vLLM requires a CUDA-capable GPU."
    echo "  Verify your NVIDIA driver is installed: https://www.nvidia.com/drivers"
    echo "  In Docker, make sure you are using --gpus all or the nvidia runtime."
    exit 1
fi

echo "  ✓ nvidia-smi found"
echo ""
echo "GPU status:"
# Print GPU model, memory and driver — useful for debugging OOM issues later
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo ""

# Check that vllm is installed in the current Python environment
if ! python -c "import vllm" &>/dev/null; then
    echo ""
    echo "ERROR: vllm package not found in the current Python environment."
    echo "  Install it with: pip install vllm"
    echo "  See https://docs.vllm.ai/en/latest/getting_started/installation.html"
    exit 1
fi

echo "  ✓ vllm package available"

# Validate that PORT is a number in a reasonable range
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [[ "$PORT" -lt 1024 ]] || [[ "$PORT" -gt 65535 ]]; then
    echo ""
    echo "ERROR: PORT must be a number between 1024 and 65535. Got: $PORT"
    exit 1
fi

echo "  ✓ port $PORT is valid"
echo ""
echo "Pre-flight checks passed."
echo ""

# =============================================================================
# SERVER LAUNCH
# =============================================================================

# Build the vllm serve command as an array so arguments with spaces are handled
# correctly and the printed command is easy to read.
CMD=(
    python -m vllm.entrypoints.openai.api_server

    # The HuggingFace model ID or local path to load
    "$MODEL_ID"

    # Listen on all interfaces inside the container so the Docker network can
    # reach this server. In production behind a load balancer, this is correct.
    --host 0.0.0.0

    # The port this server binds to
    --port "$PORT"

    # The model alias clients use in API requests (the "model" field).
    # LiteLLM routes requests using this name. It does not have to match
    # the HuggingFace ID — keep it short and descriptive.
    --served-model-name "$ALIAS"

    # Maximum combined input + output tokens for a single request.
    # This controls how much GPU memory each request uses for its KV cache.
    # Requests exceeding this length are rejected with a 400 error.
    --max-model-len "$MAX_MODEL_LEN"

    # Fraction of GPU VRAM reserved for the KV cache (paged attention blocks).
    # vLLM pre-allocates this memory at startup for fast serving.
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"

    # Number of GPUs to distribute the model across using tensor parallelism.
    # The model's weight matrices are split across GPUs, reducing per-GPU memory.
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"

    # Use BF16 (Brain Float 16) precision for model weights and computation.
    # BF16 uses half the memory of FP32 with minimal quality loss on Ampere
    # (RTX 3000/4000, A100) and newer GPUs. FP16 is an alternative but BF16
    # handles numerical overflow more gracefully for large models.
    --dtype bfloat16

    # Chunked prefill splits long input prompts into smaller chunks processed
    # together with ongoing decode requests. This prevents a single long prompt
    # from blocking the GPU for many milliseconds, improving tail latency for
    # all concurrent users. Essential for enterprise multi-user serving.
    --enable-chunked-prefill
)

# Print the exact command for the operator logs — makes debugging easy
echo "Launching vLLM server with command:"
echo "  ${CMD[*]}"
echo ""
echo "Server will be available at: http://0.0.0.0:${PORT}/v1"
echo "OpenAPI docs:                http://0.0.0.0:${PORT}/docs"
echo ""
echo "Press Ctrl+C to stop."
echo "======================================================================"

# Execute the command. The exec replaces the shell process with vLLM so that
# Docker signals (SIGTERM, SIGINT) are delivered directly to vLLM and it
# can shut down gracefully rather than being force-killed after a timeout.
exec "${CMD[@]}"
