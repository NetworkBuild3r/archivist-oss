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


_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if _is_disallowed_ip(ip_obj.ipv4_mapped):
            return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NETWORK:
        return True
    return bool(
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _resolve_and_validate_webhook_url(
    url: str, *, allow_private: bool | None = None
) -> tuple[bool, str, str | None, str]:
    """Validate *url* against SSRF and return ``(ok, reason, pinned_ip, host_header)``.

    Returning the validated IP lets :func:`fire` connect directly to that IP
    (with ``Host`` header and TLS ``sni_hostname``) without a second DNS lookup,
    eliminating TOCTOU DNS-rebinding windows.
    """
    raw = (url or "").strip()
    if not raw:
        return False, "empty webhook URL", None, ""
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False, f"disallowed webhook scheme: {parsed.scheme!r}", None, ""
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, "missing webhook hostname", None, ""

    host_header = hostname
    if parsed.port is not None:
        host_header = (
            f"[{hostname}]:{parsed.port}" if ":" in hostname else f"{hostname}:{parsed.port}"
        )

    eff_allow_private = (
        os.environ.get("ARCHIVIST_WEBHOOK_ALLOW_PRIVATE", "").strip().lower()
        in ("1", "true", "yes")
        if allow_private is None
        else allow_private
    )
    if eff_allow_private:
        return True, "", None, host_header

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".localhost", ".local")):
        return False, f"disallowed webhook host: {hostname}", None, ""

    # Check literal IP first; otherwise resolve DNS once and validate every returned IP.
    try:
        ip_lit = ipaddress.ip_address(hostname)
    except ValueError:
        ip_lit = None

    if ip_lit is not None:
        if _is_disallowed_ip(ip_lit):
            return False, f"disallowed webhook IP address: {ip_lit}", None, ""
        return True, "", str(ip_lit), host_header

    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError as exc:
        return False, f"webhook DNS resolution failed for {hostname}: {exc}", None, ""

    if not infos:
        return False, f"webhook DNS returned no addresses for {hostname}", None, ""

    pinned_ip: str | None = None
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(addr_str)
        except ValueError:
            return False, f"invalid resolved webhook IP: {addr_str}", None, ""
        if _is_disallowed_ip(ip_obj):
            return False, f"webhook host {hostname} resolved to disallowed IP {ip_obj}", None, ""
        if pinned_ip is None:
            pinned_ip = str(ip_obj)

    if pinned_ip is None:
        return False, f"webhook DNS returned no usable addresses for {hostname}", None, ""

    return True, "", pinned_ip, host_header


def validate_webhook_url(url: str, *, allow_private: bool | None = None) -> tuple[bool, str]:
    """Validate an outbound webhook URL against SSRF (INIT-037/SPEC-006, SECFIND-009).

    Blocks non-HTTP(S) schemes, cloud metadata hosts, loopback, RFC1918 private,
    RFC6598 CGNAT (100.64.0.0/10), link-local, multicast, reserved, unspecified,
    and any non-global IP addresses unless ``ARCHIVIST_WEBHOOK_ALLOW_PRIVATE=true``
    is explicitly configured.
    """
    ok, reason, _pinned_ip, _host_header = _resolve_and_validate_webhook_url(
        url, allow_private=allow_private
    )
    return ok, reason


def _build_pinned_url(url: str, pinned_ip: str) -> str:
    """Rewrite *url*'s host to *pinned_ip* while preserving scheme, port, path, and query."""
    parsed = urlparse(url)
    host_part = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    netloc = f"{host_part}:{parsed.port}" if parsed.port is not None else host_part
    return parsed._replace(netloc=netloc).geturl()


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

    ok, reason, pinned_ip, host_header = await asyncio.to_thread(
        _resolve_and_validate_webhook_url, WEBHOOK_URL
    )
    if not ok:
        logger.warning("Webhook %s blocked by SSRF guard: %s", event, reason)
        inc(WEBHOOK_FAIL, {"event": event})
        return False

    target_url = WEBHOOK_URL
    post_kwargs: dict = {"json": body}
    if pinned_ip:
        parsed = urlparse(WEBHOOK_URL)
        orig_host = (parsed.hostname or "").strip().lower().rstrip(".")
        if orig_host and orig_host != pinned_ip:
            target_url = _build_pinned_url(WEBHOOK_URL, pinned_ip)
            post_kwargs["headers"] = {"Host": host_header}
            if parsed.scheme == "https":
                post_kwargs["extensions"] = {"sni_hostname": orig_host.encode("ascii")}

    try:
        async with httpx.AsyncClient(timeout=WEBHOOK_TIMEOUT, follow_redirects=False) as client:
            resp = await client.post(target_url, **post_kwargs)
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
