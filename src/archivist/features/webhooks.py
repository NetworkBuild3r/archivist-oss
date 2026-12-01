"""Webhook dispatcher — fires HTTP POSTs on configurable Archivist events.

Events: memory_store, memory_conflict, trajectory_logged,
        annotation_added, cache_invalidated.

Configure via WEBHOOK_URL (single endpoint) or WEBHOOK_CONFIG_PATH (YAML
with per-event routing). Fires asynchronously — never blocks the caller.
"""

import asyncio
import ipaddress
import logging
import os
import socket
from datetime import UTC, datetime
from urllib.parse import urlparse

import httpx

from archivist.core.config import WEBHOOK_EVENTS, WEBHOOK_TIMEOUT, WEBHOOK_URL

logger = logging.getLogger("archivist.webhooks")

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
    }
)


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if _is_disallowed_ip(ip_obj.ipv4_mapped):
            return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_webhook_url(url: str, *, allow_private: bool | None = None) -> tuple[bool, str]:
    """Validate an outbound webhook URL against SSRF (INIT-037/SPEC-006, SECFIND-009).

    Blocks non-HTTP(S) schemes, cloud metadata hosts, loopback, RFC1918 private,
    link-local, multicast, reserved, and unspecified IP addresses unless
    ``ARCHIVIST_WEBHOOK_ALLOW_PRIVATE=true`` is explicitly configured.
    """
    raw = (url or "").strip()
    if not raw:
        return False, "empty webhook URL"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False, f"disallowed webhook scheme: {parsed.scheme!r}"
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, "missing webhook hostname"

    eff_allow_private = (
        os.environ.get("ARCHIVIST_WEBHOOK_ALLOW_PRIVATE", "").strip().lower()
        in ("1", "true", "yes")
        if allow_private is None
        else allow_private
    )
    if eff_allow_private:
        return True, ""

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".localhost", ".local")):
        return False, f"disallowed webhook host: {hostname}"

    # Check literal IP first; otherwise resolve DNS and validate every returned IP.
    try:
        ip_lit = ipaddress.ip_address(hostname)
    except ValueError:
        ip_lit = None

    if ip_lit is not None:
        if _is_disallowed_ip(ip_lit):
            return False, f"disallowed webhook IP address: {ip_lit}"
        return True, ""

    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError as exc:
        return False, f"webhook DNS resolution failed for {hostname}: {exc}"

    if not infos:
        return False, f"webhook DNS returned no addresses for {hostname}"

    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(addr_str)
        except ValueError:
            return False, f"invalid resolved webhook IP: {addr_str}"
        if _is_disallowed_ip(ip_obj):
            return False, f"webhook host {hostname} resolved to disallowed IP {ip_obj}"

    return True, ""


async def fire(event: str, payload: dict) -> bool:
    """Fire a webhook for the given event. Returns True if accepted, False on error."""
    if not WEBHOOK_URL:
        return False
    if WEBHOOK_EVENTS and event not in WEBHOOK_EVENTS:
        return False

    body = {
        "event": event,
        "timestamp": datetime.now(UTC).isoformat(),
        "data": payload,
    }

    from archivist.core.metrics import WEBHOOK_FAIL, WEBHOOK_FIRE, inc

    inc(WEBHOOK_FIRE, {"event": event})

    ok, reason = await asyncio.to_thread(validate_webhook_url, WEBHOOK_URL)
    if not ok:
        logger.warning("Webhook %s blocked by SSRF guard: %s", event, reason)
        inc(WEBHOOK_FAIL, {"event": event})
        return False

    try:
        async with httpx.AsyncClient(timeout=WEBHOOK_TIMEOUT, follow_redirects=False) as client:
            resp = await client.post(WEBHOOK_URL, json=body)
            if resp.status_code >= 300:
                logger.warning("Webhook %s returned %d", event, resp.status_code)
                inc(WEBHOOK_FAIL, {"event": event})
                return False
            return True
    except Exception as e:
        logger.warning("Webhook %s failed: %s", event, e)
        inc(WEBHOOK_FAIL, {"event": event})
        return False


_pending_fires: set[asyncio.Task] = set()


def _log_fire_exception(task: asyncio.Task):
    """Log unhandled exceptions from fire-and-forget webhook tasks."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Webhook task %r failed: %s", task.get_name(), exc)


def fire_background(event: str, payload: dict):
    """Schedule a webhook fire without awaiting it (fire-and-forget).

    Task references are held in _pending_fires so they are not garbage-collected
    before completion and any exceptions are logged rather than silently dropped.
    """
    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(fire(event, payload), name=f"webhook_{event}")
        _pending_fires.add(task)
        task.add_done_callback(_log_fire_exception)
        task.add_done_callback(_pending_fires.discard)
    except RuntimeError:
        pass
