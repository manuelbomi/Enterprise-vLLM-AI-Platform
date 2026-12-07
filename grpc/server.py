"""
grpc/server.py — Enterprise AI gRPC Inference Server

PURPOSE
-------
This module runs the gRPC server that exposes the InferenceService defined
in inference.proto. It acts as a bridge between internal microservices that
prefer gRPC (for speed, type safety, and streaming) and the LiteLLM proxy
that routes requests to the correct vLLM backend.

ARCHITECTURE
------------
  Internal service (Go / Java / Python)
      ↓  gRPC (binary, fast)
  This server (port 50051)
      ↓  HTTP/JSON (OpenAI-compatible)
  LiteLLM proxy (port 4000)
      ↓  HTTP/JSON
  vLLM backend (port 8000–8003)

GENERATED CODE REQUIREMENT
--------------------------
Before importing inference_pb2 and inference_pb2_grpc, you must generate them
from the .proto file. Run this command from the project root:

  pip install grpcio-tools
  python -m grpc_tools.protoc \\
      -I./grpc \\
      --python_out=./grpc \\
      --grpc_python_out=./grpc \\
      ./grpc/inference.proto

This creates:
  grpc/inference_pb2.py       — message classes
  grpc/inference_pb2_grpc.py  — service base class and stub

RUNNING THE SERVER
------------------
  export LITELLM_URL=http://litellm:4000
  export GRPC_PORT=50051
  python grpc/server.py

Or via Docker Compose: the grpc service handles this automatically.
"""

import json
import logging
import os
import time

import grpc
import httpx
from concurrent import futures

# These modules are generated from inference.proto.
# See the docstring above for the generation command.
import inference_pb2
import inference_pb2_grpc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# URL of the LiteLLM proxy. All inference requests are forwarded here.
# LiteLLM then routes to the appropriate vLLM backend based on the model alias.
LITELLM_URL = os.environ.get("LITELLM_URL", "http://localhost:4000")

# TCP port for the gRPC server to listen on
GRPC_PORT = int(os.environ.get("GRPC_PORT", "50051"))

# Platform version — echoed back in health checks
PLATFORM_VERSION = os.environ.get("PLATFORM_VERSION", "1.0.0")

# LiteLLM master key for authenticated proxy calls
LITELLM_MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] grpc-server %(message)s",
)
logger = logging.getLogger("grpc_server")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _litellm_headers() -> dict:
    """Return HTTP headers for LiteLLM requests, including auth if configured."""
    headers = {"Content-Type": "application/json"}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"
    return headers


def _build_openai_payload(request: inference_pb2.ChatRequest) -> dict:
    """
    Convert a ChatRequest proto message into an OpenAI-compatible JSON payload.

    LiteLLM speaks the OpenAI chat completions format, so we map the proto
    fields to the JSON structure OpenAI expects.
    """
    return {
        "model": request.model,
        "messages": [
            {"role": msg.role, "content": msg.content}
            for msg in request.messages
        ],
        "max_tokens": request.max_tokens or 1024,
        "temperature": request.temperature if request.temperature > 0 else 0.0,
        # Pass through metadata for LiteLLM's usage tracking
        "user": request.user_id,
        "metadata": {
            "request_id": request.request_id,
            "role": request.role,
            "department_context": request.department_context,
        },
    }


# ---------------------------------------------------------------------------
# Service Implementation
# ---------------------------------------------------------------------------

class InferenceServiceServicer(inference_pb2_grpc.InferenceServiceServicer):
    """
    Concrete implementation of the InferenceService gRPC contract.

    Each method in this class corresponds to an RPC defined in inference.proto.
    The class inherits from the auto-generated InferenceServiceServicer base
    class (in inference_pb2_grpc.py) which provides the method stubs.
    """

    def __init__(self):
        # Shared httpx client for all non-streaming requests.
        # Using a persistent client reuses TCP connections (keep-alive),
        # which is significantly faster than opening a new connection per call.
        self._http = httpx.Client(
            base_url=LITELLM_URL,
            timeout=120.0,   # 120s — allow time for long document analysis
            headers=_litellm_headers(),
        )
        logger.info("InferenceServiceServicer initialised (LiteLLM: %s)", LITELLM_URL)

    # -------------------------------------------------------------------------
    # Chat RPC — single request / response
    # -------------------------------------------------------------------------

    def Chat(
        self,
        request: inference_pb2.ChatRequest,
        context: grpc.ServicerContext,
    ) -> inference_pb2.ChatResponse:
        """
        Process a single chat inference request and return the full response.

        Flow:
          1. Translate proto ChatRequest → OpenAI JSON payload
          2. POST to LiteLLM /chat/completions
          3. Translate OpenAI JSON response → proto ChatResponse
          4. Return to caller

        On any HTTP error, set a gRPC status code and details so the caller
        receives a structured error rather than a generic exception.
        """
        t_start = time.perf_counter()
        payload = _build_openai_payload(request)

        logger.info(
            "Chat request_id=%s user=%s model=%s dept=%s",
            request.request_id,
            request.user_id,
            request.model,
            request.department_context,
        )

        try:
            resp = self._http.post("/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "LiteLLM HTTP error request_id=%s status=%d body=%s",
                request.request_id,
                exc.response.status_code,
                exc.response.text[:200],
            )
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Upstream error {exc.response.status_code}")
            return inference_pb2.ChatResponse()
        except httpx.RequestError as exc:
            logger.error(
                "LiteLLM connection error request_id=%s: %s",
                request.request_id,
                exc,
            )
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details("LiteLLM proxy unreachable")
            return inference_pb2.ChatResponse()

        data = resp.json()
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})

        logger.info(
            "Chat complete request_id=%s latency_ms=%.1f tokens=%d+%d",
            request.request_id,
            latency_ms,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )

        return inference_pb2.ChatResponse(
            request_id=request.request_id,
            model=data.get("model", request.model),
            content=choice.get("content", ""),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            served_by=data.get("x-served-by", LITELLM_URL),
        )

    # -------------------------------------------------------------------------
    # ChatStream RPC — server-side streaming
    # -------------------------------------------------------------------------

    def ChatStream(
        self,
        request: inference_pb2.ChatRequest,
        context: grpc.ServicerContext,
    ):
        """
        Stream the AI response token by token using server-sent events.

        LiteLLM forwards the stream from vLLM. We parse the SSE lines
        (data: {...}) and yield a ChatChunk proto for each token.

        The caller receives text as it is generated rather than waiting for
        the full response — critical for a good interactive UI experience.
        """
        payload = _build_openai_payload(request)
        payload["stream"] = True  # Enable SSE streaming

        logger.info(
            "ChatStream request_id=%s user=%s model=%s",
            request.request_id,
            request.user_id,
            request.model,
        )

        try:
            # Use a streaming httpx request — does not load the full body into memory
            with httpx.stream(
                "POST",
                f"{LITELLM_URL}/chat/completions",
                json=payload,
                headers=_litellm_headers(),
                timeout=120.0,
            ) as resp:
                resp.raise_for_status()

                for line in resp.iter_lines():
                    # SSE lines start with "data: "
                    if not line.startswith("data: "):
                        continue

                    data_str = line[len("data: "):]

                    # The stream ends with the sentinel "data: [DONE]"
                    if data_str.strip() == "[DONE]":
                        yield inference_pb2.ChatChunk(
                            request_id=request.request_id,
                            delta="",
                            finished=True,
                        )
                        return

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    delta = (
                        chunk.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                    )

                    if delta:
                        yield inference_pb2.ChatChunk(
                            request_id=request.request_id,
                            delta=delta,
                            finished=False,
                        )

        except httpx.HTTPStatusError as exc:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Upstream error {exc.response.status_code}")
            return
        except httpx.RequestError as exc:
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details("LiteLLM proxy unreachable")
            return

    # -------------------------------------------------------------------------
    # ListModels RPC
    # -------------------------------------------------------------------------

    def ListModels(
        self,
        request: inference_pb2.ListModelsRequest,
        context: grpc.ServicerContext,
    ) -> inference_pb2.ListModelsResponse:
        """
        Return the list of models available through the LiteLLM proxy.

        Calls LiteLLM's /models endpoint (OpenAI-compatible) and translates
        the response into proto ModelInfo messages.
        """
        try:
            resp = self._http.get("/models")
            resp.raise_for_status()
        except (httpx.HTTPStatusError, httpx.RequestError) as exc:
            logger.error("ListModels failed: %s", exc)
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details("Could not reach LiteLLM proxy")
            return inference_pb2.ListModelsResponse()

        data = resp.json()
        model_infos = []
        for item in data.get("data", []):
            model_infos.append(
                inference_pb2.ModelInfo(
                    name=item.get("id", ""),
                    description=item.get("description", ""),
                    max_tokens=item.get("max_tokens", 4096),
                    available=True,
                )
            )

        return inference_pb2.ListModelsResponse(models=model_infos)

    # -------------------------------------------------------------------------
    # GetHealth RPC
    # -------------------------------------------------------------------------

    def GetHealth(
        self,
        request: inference_pb2.HealthRequest,
        context: grpc.ServicerContext,
    ) -> inference_pb2.HealthResponse:
        """
        Return the health status of the gRPC server and LiteLLM proxy.

        Called by Kubernetes readiness probes and monitoring systems.
        A simple /health check on LiteLLM determines whether the proxy is up.
        """
        try:
            resp = self._http.get("/health", timeout=5.0)
            litellm_up = resp.status_code < 500
        except Exception:
            litellm_up = False

        status = "healthy" if litellm_up else "degraded"
        logger.debug("GetHealth → %s", status)

        return inference_pb2.HealthResponse(
            status=status,
            version=PLATFORM_VERSION,
            models_loaded=4,  # TODO: query actual count from model registry
        )


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------

def serve() -> None:
    """
    Initialise and start the gRPC server.

    Uses a thread pool executor so multiple RPC calls can be handled
    concurrently. The pool size (10) balances CPU core usage with the number
    of in-flight requests expected from internal services.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=[
            # Increase max message size for large document analysis requests
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),   # 64 MB
            ("grpc.max_send_message_length",    64 * 1024 * 1024),   # 64 MB
            # Keep-alive settings for long-running enterprise service mesh
            ("grpc.keepalive_time_ms",          30_000),  # ping every 30s
            ("grpc.keepalive_timeout_ms",       10_000),  # 10s to respond
        ],
    )

    inference_pb2_grpc.add_InferenceServiceServicer_to_server(
        InferenceServiceServicer(), server
    )

    listen_addr = f"[::]:{GRPC_PORT}"
    server.add_insecure_port(listen_addr)

    logger.info("gRPC server starting on %s", listen_addr)
    logger.info("LiteLLM backend: %s", LITELLM_URL)
    logger.info(
        "For TLS in production, replace add_insecure_port with "
        "add_secure_port and pass a ServerCredentials object."
    )

    server.start()

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down gRPC server...")
        server.stop(grace=5)  # 5 seconds for in-flight RPCs to complete


if __name__ == "__main__":
    serve()
