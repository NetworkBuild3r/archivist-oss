"""Single-URL Hybrid OAuth + Agent-Key Gateway contract helpers (INIT-028/SPEC-006, ADR-015).

Defines the exact header forwarding contract between an edge OAuth 2.1 gateway
(e.g. ``archivist-oauth`` on ``https://mcp-archivist.ibhacked.us/mcp``) and the
Archivist upstream server:

1. **Agent / Admin / Enrollment bearer passthrough:**
   When ``Authorization: Bearer arch_ag_...`` (or ``arch_ad_...``, ``arch_en_...``)
   arrives at the public gateway:
   - Strip any client-supplied ``X-Archivist-Human-*`` headers (anti-spoofing).
   - Forward ``Authorization`` verbatim to Archivist.
   - Inject ``X-Archivist-Ingress: external`` so Archivist enforces ``allow_external``.
   - Do **not** wrap upstream ``401``/``403`` in an OAuth ``WWW-Authenticate`` challenge.

2. **Verified Human OAuth 2.1 assertion:**
   When a human IDE client (e.g. Cursor / Claude Desktop) authenticates via Google SSO:
   - Strip ``Authorization`` (never inject a shared ``ARCHIVIST_API_KEY``).
   - Inject ``X-Archivist-Human-Subject``, ``X-Archivist-Human-Timestamp``, and
     ``X-Archivist-Human-Sig = HMAC-SHA256(secret, f"{subject}:{timestamp}")``.
   - Inject ``X-Archivist-Ingress: external``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from archivist.security.auth_service import (
    is_archivist_token,
    sign_gateway_human_assertion,
)

HEADER_HUMAN_SUBJECT = "X-Archivist-Human-Subject"
HEADER_HUMAN_TIMESTAMP = "X-Archivist-Human-Timestamp"
HEADER_HUMAN_SIG = "X-Archivist-Human-Sig"
HEADER_INGRESS = "X-Archivist-Ingress"

_SPOOFABLE_GATEWAY_HEADERS = frozenset(
    {
        HEADER_HUMAN_SUBJECT.lower(),
        HEADER_HUMAN_TIMESTAMP.lower(),
        HEADER_HUMAN_SIG.lower(),
        HEADER_INGRESS.lower(),
    }
)


def is_agent_passthrough_auth(authorization_header: str | None) -> bool:
    """Return True if *authorization_header* carries an ``arch_`` zero-trust bearer token."""
    raw = (authorization_header or "").strip()
    if not raw.lower().startswith("bearer "):
        return False
    token = raw[7:].strip()
    return is_archivist_token(token)


def build_signed_human_headers(
    subject: str,
    hmac_secret: str,
    *,
    timestamp: int | None = None,
    ingress: str = "external",
) -> dict[str, str]:
    """Build signed ``X-Archivist-Human-*`` headers for an OAuth-authenticated human."""
    ts = str(int(time.time() if timestamp is None else timestamp))
    sig = sign_gateway_human_assertion(subject, ts, hmac_secret)
    return {
        HEADER_HUMAN_SUBJECT: subject,
        HEADER_HUMAN_TIMESTAMP: ts,
        HEADER_HUMAN_SIG: sig,
        HEADER_INGRESS: ingress,
    }


def route_gateway_request_headers(
    incoming_headers: Mapping[str, str],
    *,
    verified_oauth_subject: str | None = None,
    gateway_hmac_secret: str = "",
    ingress: str = "external",
    timestamp: int | None = None,
) -> tuple[str, dict[str, str]]:
    """Compute upstream headers for a single-URL hybrid gateway request.

    Returns ``(route_mode, upstream_headers)`` where ``route_mode`` is one of:
    - ``"agent_passthrough"`` — ``arch_*`` bearer token forwarded verbatim; human headers stripped.
    - ``"oauth_human"`` — verified OAuth subject signed via HMAC; ``Authorization`` stripped.
    - ``"oauth_challenge"`` — unauthenticated request; gateway should return OAuth 401 challenge.
    """
    # Always strip client-supplied gateway trust headers to prevent spoofing.
    cleaned = {
        k: v
        for k, v in incoming_headers.items()
        if k.lower() not in _SPOOFABLE_GATEWAY_HEADERS
    }
    auth_val = next(
        (v for k, v in incoming_headers.items() if k.lower() == "authorization"),
        "",
    )

    if is_agent_passthrough_auth(auth_val):
        cleaned[HEADER_INGRESS] = ingress
        return "agent_passthrough", cleaned

    if verified_oauth_subject:
        if not gateway_hmac_secret:
            raise ValueError("gateway_hmac_secret is required to sign human assertions")
        # Remove OAuth access token / X-API-Key before forwarding upstream.
        cleaned = {
            k: v
            for k, v in cleaned.items()
            if k.lower() not in ("authorization", "x-api-key")
        }
        cleaned.update(
            build_signed_human_headers(
                verified_oauth_subject,
                gateway_hmac_secret,
                timestamp=timestamp,
                ingress=ingress,
            )
        )
        return "oauth_human", cleaned

    return "oauth_challenge", cleaned
