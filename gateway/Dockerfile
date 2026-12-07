# =============================================================================
# Enterprise AI Gateway — Dockerfile
#
# Builds a lightweight Python 3.11 container running the FastAPI gateway.
# The gateway is the only container that is exposed to the outside world
# (port 8080). All other services communicate over the internal Docker network.
# =============================================================================

FROM python:3.11-slim

# Set working directory for all subsequent commands
WORKDIR /app

# Install system dependencies.
# curl is needed for the Docker healthcheck command.
# --no-install-recommends keeps the image small by skipping optional extras.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies.
# We copy requirements first so Docker can cache this layer — if only the
# application code changes (not the requirements), Docker reuses the cached
# install and the build is much faster.
RUN pip install --no-cache-dir \
    fastapi==0.111.0 \
    uvicorn[standard]==0.29.0 \
    httpx==0.27.0 \
    "python-jose[cryptography]==3.3.0" \
    pydantic==2.7.1 \
    prometheus-fastapi-instrumentator==6.1.0

# Copy the application source code into the container.
# We copy contracts/ first because gateway/ imports from it.
COPY contracts/ ./contracts/
COPY gateway/ ./gateway/

# Create the logs directory the audit logger writes to
RUN mkdir -p /app/logs

# Expose the port FastAPI listens on.
# This documents the port — the actual binding is in docker-compose.yml.
EXPOSE 8080

# Start the gateway with uvicorn.
# --host 0.0.0.0 makes it reachable from outside the container.
# --workers 1 is correct for a single container; scale by running more containers.
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
