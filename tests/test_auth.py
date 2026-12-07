"""
tests/test_auth.py — Unit tests for JWT authentication and RBAC

PURPOSE
-------
The gateway's auth layer creates and verifies JWT tokens for every request.
These tests verify that:
  - Valid tokens are created and accepted correctly
  - Expired tokens are rejected (not silently accepted)
  - Tampered or garbage tokens are rejected
  - Each role carries the correct permission set

WHY JWT EXPIRY MATTERS IN ENTERPRISE
--------------------------------------
If expired tokens were silently accepted, a compromised token (from a data
breach, a debug log, or a phishing attack) would remain valid indefinitely.
Short-lived tokens (default: 1 hour) limit the blast radius of any leak.

RUN THESE TESTS
---------------
  pip install pytest
  pytest tests/test_auth.py -v
"""

import os
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException

# Set a test secret before importing auth (the module reads it at import time)
os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-unit-tests-only"

from gateway.auth import (
    ROLE_PERMISSIONS,
    create_access_token,
    verify_token,
)


# =============================================================================
# TOKEN CREATION AND VERIFICATION
# =============================================================================

def test_create_and_verify_token():
    """A freshly created token must be accepted by verify_token.

    This is the happy path: a user logs in, gets a token, then uses that
    token to make an API request. The token must round-trip successfully.
    """
    payload = {
        "sub": "emp-42",         # subject: the user's ID
        "role": "developer",
        "department": "Engineering",
    }
    token = create_access_token(payload, expires_delta=timedelta(hours=1))
    assert isinstance(token, str)
    assert len(token) > 20  # JWTs are always long strings

    # verify_token must return the decoded claims without raising
    claims = verify_token(token)
    assert claims["sub"] == "emp-42"
    assert claims["role"] == "developer"


def test_expired_token_raises_401():
    """A token whose expiry is in the past must be rejected with HTTP 401.

    Setting expires_delta to a negative timedelta creates an already-expired
    token. The verify_token function must detect this and raise an HTTPException
    rather than silently accepting it.
    """
    payload = {"sub": "emp-99", "role": "hr"}
    # Create a token that expired 5 minutes ago
    token = create_access_token(payload, expires_delta=timedelta(minutes=-5))

    with pytest.raises(HTTPException) as exc_info:
        verify_token(token)

    assert exc_info.value.status_code == 401
    # The error detail must mention expiry, not just "invalid"
    assert "expired" in exc_info.value.detail.lower()


def test_invalid_token_raises_401():
    """A garbage string must be rejected with HTTP 401.

    This covers cases where someone sends a random string as a Bearer token —
    for example, an accidental API key collision or a deliberate attack.
    """
    with pytest.raises(HTTPException) as exc_info:
        verify_token("this.is.not.a.valid.jwt.token")

    assert exc_info.value.status_code == 401


def test_tampered_token_raises_401():
    """A token with its signature stripped must be rejected.

    JWTs have three parts separated by dots. Removing the signature invalidates
    the HMAC check. This test verifies the signature is actually verified.
    """
    payload = {"sub": "emp-01", "role": "executive"}
    token = create_access_token(payload, expires_delta=timedelta(hours=1))

    # Strip the signature (last segment after the final dot)
    parts = token.split(".")
    assert len(parts) == 3
    tampered = parts[0] + "." + parts[1] + ".invalidsignature"

    with pytest.raises(HTTPException) as exc_info:
        verify_token(tampered)

    assert exc_info.value.status_code == 401


def test_empty_token_raises_401():
    """An empty string must be rejected immediately without attempting to decode."""
    with pytest.raises(HTTPException) as exc_info:
        verify_token("")

    assert exc_info.value.status_code == 401


# =============================================================================
# ROLE PERMISSIONS
# =============================================================================

def test_role_permissions_all_roles_defined():
    """Every expected enterprise role must have a permissions entry.

    If a new role is added to the system but not to ROLE_PERMISSIONS, users
    with that role would have no access. This test catches that mistake.
    """
    expected_roles = {
        "developer",
        "engineer",
        "executive",
        "hr",
        "maintenance",
        "logistics",
        "admin",
    }
    defined_roles = set(ROLE_PERMISSIONS.keys())
    missing = expected_roles - defined_roles
    assert not missing, f"Roles missing from ROLE_PERMISSIONS: {missing}"


def test_developer_can_access_code_model():
    """Developers must be allowed to use the 'code' model alias."""
    perms = ROLE_PERMISSIONS["developer"]
    assert "code" in perms["allowed_models"]


def test_executive_cannot_access_code_model():
    """Executives must not be allowed to use the 'code' model.

    The code model is intended for technical users. Routing executive requests
    there wastes capacity and produces off-topic responses.
    """
    perms = ROLE_PERMISSIONS["executive"]
    assert "code" not in perms["allowed_models"]


def test_admin_can_access_all_models():
    """Admins must have access to every model for maintenance and testing."""
    perms = ROLE_PERMISSIONS["admin"]
    # Admin permissions use a wildcard or contain all model aliases
    all_models = {"general", "code", "fast", "analysis"}
    admin_models = set(perms["allowed_models"])
    assert all_models.issubset(admin_models) or perms.get("allow_all_models", False)


def test_hr_rate_limit_is_lower_than_developer():
    """HR users have a lower rate limit than developers.

    Developers may build automated tools that generate many requests.
    HR users are always human, so a lower default is appropriate and
    reduces risk of accidental runaway scripts.
    """
    hr_limit = ROLE_PERMISSIONS["hr"]["rate_limit_per_minute"]
    dev_limit = ROLE_PERMISSIONS["developer"]["rate_limit_per_minute"]
    assert hr_limit <= dev_limit


def test_each_role_has_required_fields():
    """Every role entry must have 'allowed_models' and 'rate_limit_per_minute'.

    Missing fields cause KeyErrors at runtime. Catching them here in tests
    is far cheaper than debugging a production 500 error.
    """
    required_fields = {"allowed_models", "rate_limit_per_minute"}
    for role, perms in ROLE_PERMISSIONS.items():
        missing = required_fields - set(perms.keys())
        assert not missing, (
            f"Role '{role}' is missing required permission fields: {missing}"
        )
