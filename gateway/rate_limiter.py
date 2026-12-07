"""
gateway/rate_limiter.py — Sliding-Window Per-User Rate Limiter

OVERVIEW
--------
This module prevents any single user from overwhelming the AI backend with
too many requests.  It uses a sliding-window algorithm:  for each user we
keep a record of when their last N requests were made, then count how many
of those timestamps fall within the last 60 seconds.

WHY RATE LIMITING?
------------------
vLLM models have a fixed GPU memory budget.  Unbounded request rates from
one heavy user can starve other users of capacity.  Rate limits enforce fair
sharing across departments and protect infrastructure costs.

Each role in USER_ROLES has a different requests_per_minute budget:
  - Developers/Engineers : 60 rpm  (active coding sessions)
  - Executives           : 20 rpm  (periodic briefings)
  - HR / Maintenance / Logistics : 30 rpm

HOW THE SLIDING WINDOW WORKS
-----------------------------
For user "alice" with a 60 rpm limit:

  Time →   0s  1s  2s  ...  59s  60s  61s
  Requests: R   R   R   ...  R    R    R

At second 61, we look back 60 seconds.  If 60 or more requests land in that
window, the next request is rejected.  One second later, the oldest request
drops out of the window and a new slot opens up.

This is fairer than a fixed window (which resets on the minute boundary and
can allow bursts of 2× the limit at the reset point).

THREAD SAFETY
-------------
The gateway runs multiple async workers.  Python's GIL does not protect
deque operations across threads.  We use a threading.Lock to ensure no two
workers corrupt the same user's request queue simultaneously.
"""

import threading
import time
from collections import deque

from fastapi import HTTPException, status

from gateway.auth import USER_ROLES


class RateLimiter:
    """
    In-memory sliding-window rate limiter.

    State
    -----
    _windows : dict mapping user_id → deque of request timestamps (floats).
               Each deque holds at most `requests_per_minute` entries, so
               memory per user is bounded even under sustained load.

    _lock    : A single re-entrant lock protecting all window state.
               Fine-grained per-user locking would be faster at high
               concurrency, but adds complexity; a global lock is correct
               and sufficient for most enterprise deployments.

    Usage
    -----
        rate_limiter.check_rate_limit(user_id="alice", role="developer")
        # Raises HTTP 429 if the limit is exceeded, otherwise returns silently.
    """

    def __init__(self) -> None:
        # Maps user_id → deque of recent request timestamps.
        # We initialise lazily (on first request) rather than at startup.
        self._windows: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check_rate_limit(self, user_id: str, role: str) -> None:
        """
        Check whether a user is within their per-role rate limit.

        Parameters
        ----------
        user_id : Unique user identifier from the JWT payload.
        role    : The user's role key (looked up in USER_ROLES).

        Raises
        ------
        HTTPException 429 (Too Many Requests) if the user has exceeded their
        requests_per_minute budget for the current 60-second window.
        The response includes a Retry-After header so API clients can back off
        intelligently instead of hammering the gateway with retries.

        Returns
        -------
        None — the caller continues normally if the limit has not been hit.
        """
        # Look up the per-role limit.  Admin role gets the highest limit.
        role_config = USER_ROLES.get(role, USER_ROLES["admin"])
        limit = role_config["requests_per_minute"]

        now = time.monotonic()
        window_start = now - 60.0  # We look at the last 60 seconds only

        with self._lock:
            # Create the window deque on first access.
            # maxlen=limit means the deque never grows beyond the limit size,
            # which bounds memory usage per user automatically.
            if user_id not in self._windows:
                self._windows[user_id] = deque(maxlen=limit)

            window = self._windows[user_id]

            # Remove timestamps that have slid out of the 60-second window.
            # Because deques are ordered (oldest first), we can pop from the
            # left until we reach a timestamp that is still in the window.
            while window and window[0] < window_start:
                window.popleft()

            # Count requests remaining in the current window.
            current_count = len(window)

            if current_count >= limit:
                # Calculate how many seconds until the oldest request drops
                # out of the window and a new slot opens up.
                oldest = window[0]
                retry_after = int(oldest - window_start) + 1

                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded for role '{role}': "
                        f"{limit} requests per minute allowed. "
                        f"Please wait {retry_after} seconds before retrying."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )

            # Request is within the limit — record this timestamp and proceed.
            window.append(now)


# ---------------------------------------------------------------------------
# MODULE-LEVEL SINGLETON
# ---------------------------------------------------------------------------

# One shared RateLimiter instance for the whole application process.
# In a multi-process deployment (e.g. gunicorn with multiple workers), each
# worker has its own in-memory state.  For true cross-process rate limiting,
# replace this with a Redis-backed implementation using the same interface.
rate_limiter = RateLimiter()
