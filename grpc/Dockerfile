# =============================================================================
# Enterprise gRPC Inference Server — Dockerfile
#
# Builds the gRPC server that provides a high-throughput, low-latency
# alternative to the REST gateway for internal service-to-service calls.
#
# IMPORTANT: This container generates Python gRPC stubs from inference.proto
# at build time. If you update inference.proto, rebuild this container.
# =============================================================================

FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies for gRPC
RUN pip install --no-cache-dir \
    grpcio==1.64.0 \
    grpcio-tools==1.64.0 \
    httpx==0.27.0 \
    pydantic==2.7.1

# Copy the proto definition and server code
COPY grpc/ ./grpc/

# Generate Python gRPC stubs from inference.proto.
# This produces two files:
#   grpc/inference_pb2.py       — message classes
#   grpc/inference_pb2_grpc.py  — service stub and servicer classes
# These are .gitignored because they are generated artifacts, not source code.
RUN python -m grpc_tools.protoc \
    -I./grpc \
    --python_out=./grpc \
    --grpc_python_out=./grpc \
    ./grpc/inference.proto

# Expose the standard gRPC port
EXPOSE 50051

# Start the gRPC server
CMD ["python", "grpc/server.py"]
