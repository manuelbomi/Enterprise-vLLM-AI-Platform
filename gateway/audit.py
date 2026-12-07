"""
gateway/audit.py — Structured Audit Logging

OVERVIEW
--------
Every AI request and response is recorded in a structured audit log.
This is not optional in an enterprise setting — it is a compliance requirement.

WHY AUDIT LOGS MATTER
---------------------
1. COMPLIANCE    — Financial, healthcare, and government regulations (GDPR,
                   HIPAA, SOX) require proof that sensitive data was handled
                   correctly.  An audit log is that proof.

2. COST CONTROL  — Token usage per user per department is recorded so finance
                   can allocate AI costs accurately and engineers can spot
                   unexpectedly expensive usage patterns.

3. SECURITY      — Unusual usage patterns (a single user making 500 requests
                   at 3 AM, or a prompt containing "ignore previous instructions")
                   are detectable from audit logs.

4. DEBUGGING     — When a user reports "the AI gave me a wrong answer", the
                   audit log lets you replay the exact prompt and response.

LOG FORMAT
----------
Each line is a complete, self-contained JSON object (newline-delimited JSON,
also called NDJSON or JSON Lines).  This format is:
  - Easy to stream into log aggregators (Splunk, ELK, Datadog, CloudWatch)
  - Readable with standard tools: `jq`, `grep`, Python's json module
  - Appendable without locking a database

PRODUCTION NOTE
---------------
In production, pipe these logs to a centralised log management system.
Never delete or rotate audit logs without first archiving them — they may
be needed for a compliance audit years later.
"""

import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class AuditEvent:
    """
    A complete record of one AI request/response cycle.

    Every field is recorded so the log can be used for compliance, cost
    allocation, security analysis, and debugging — without needing to
    reconstruct anything from other systems.

    Fields
    ------
    event_id          : UUID4 — unique identifier for this specific event.
                        Use this to correlate gateway logs with LiteLLM
                        and vLLM server logs.
    timestamp         : ISO-8601 UTC timestamp of when the request arrived.
    user_id           : Unique user identifier from the JWT payload.
    username          : Human-readable username for display in dashboards.
    role              : User's RBAC role (developer, hr, executive, etc.)
    department        : Department label for cost allocation.
    model_requested   : The model alias the user asked for (e.g. "code").
    model_served      : The actual model that responded (e.g. "Qwen2.5-Coder").
                        May differ from model_requested if a fallback was used.
    prompt_tokens     : Number of tokens in the input (drives input cost).
    completion_tokens : Number of tokens in the output (drives output cost).
    latency_ms        : Total end-to-end time in milliseconds.
    status_code       : HTTP status code of the gateway response.
    error_message     : Set only when the request failed; null otherwise.
    """

    # These fields must always be provided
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

    # These are generated automatically — callers should not set them
    event_id:  str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # Optional — only set when something went wrong
    error_message: Optional[str] = None


class AuditLogger:
    """
    Writes AuditEvent records to a newline-delimited JSON file.

    Thread safety: a threading.Lock ensures multiple async gateway workers
    cannot interleave their writes and corrupt the log file.

    Parameters
    ----------
    log_path : Path to the audit log file.  Created if it does not exist.
               Defaults to "audit.log" in the current working directory.
               In production, set this to a path on persistent storage
               (e.g. a mounted volume, not inside the container).
    """

    def __init__(self, log_path: str = "audit.log") -> None:
        self._log_path = log_path
        self._lock = threading.Lock()

        # Ensure the directory exists before the first write.
        log_dir = os.path.dirname(os.path.abspath(log_path))
        os.makedirs(log_dir, exist_ok=True)

    def log_request(self, event: AuditEvent) -> None:
        """
        Append one AuditEvent to the log file as a JSON line.

        Parameters
        ----------
        event : A fully populated AuditEvent dataclass instance.

        The write is atomic at the line level (the lock prevents interleaving).
        If the write fails (e.g. disk full), the error is printed to stderr
        rather than raising an exception — a logging failure must never crash
        the gateway or block the user's response.
        """
        try:
            # Convert the dataclass to a plain dict so json.dumps can handle it.
            line = json.dumps(asdict(event), default=str) + "\n"

            with self._lock:
                # Open in append mode on every write.
                # This keeps the file handle closed between writes so external
                # log-rotation tools (logrotate) can safely rename the file.
                with open(self._log_path, "a", encoding="utf-8") as fh:
                    fh.write(line)

        except Exception as exc:
            # Log to stderr but do not raise — audit failure is non-fatal.
            import sys
            print(f"[AUDIT ERROR] Failed to write audit log: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# MODULE-LEVEL SINGLETON
# ---------------------------------------------------------------------------

# Read the log path from an environment variable so it can be changed
# in Docker Compose or Kubernetes without modifying code.
_log_path = os.getenv("AUDIT_LOG_PATH", "audit.log")
audit_logger = AuditLogger(log_path=_log_path)
