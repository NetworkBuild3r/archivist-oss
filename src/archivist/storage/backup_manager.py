"""Backup and restore engine for Archivist memory stores.

Backs up:
  - Qdrant collections via the native snapshot REST API
  - SQLite graph.db via Python's online backup API  (GRAPH_BACKEND=sqlite)
  - PostgreSQL database via ``pg_dump`` custom format (GRAPH_BACKEND=postgres)
  - Optionally, memory source files as a tarball

Each snapshot is a timestamped directory under BACKUP_DIR containing the above
artefacts plus a manifest.json with metadata for validation during restore.

Postgres backup requirements
----------------------------
``pg_dump`` and ``pg_restore`` / ``psql`` must be installed and on ``PATH``
(they are included in the ``postgresql-client`` package on most distributions
and in the official ``postgres`` Docker image).  The ``DATABASE_URL``
environment variable is used to derive the connection parameters.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from archivist import __version__ as ARCHIVIST_VERSION
from archivist.core.config import (
    BACKUP_DIR,
    BACKUP_INCLUDE_FILES,
    BACKUP_RETENTION_COUNT,
    DATABASE_URL,
    GRAPH_BACKEND,
    MEMORY_ROOT,
    QDRANT_COLLECTION,
    QDRANT_URL,
    SQLITE_PATH,
    VECTOR_DIM,
)
from archivist.storage.collection_router import collections_for_query
from archivist.storage.sqlite_pool import _get_graph_write_lock

logger = logging.getLogger("archivist.backup")

MANIFEST_VERSION = 1


class SnapshotPathError(ValueError):
    """Raised when a snapshot_id would resolve outside BACKUP_DIR.

    A ``ValueError`` subclass so any existing ``except ValueError`` handling still
    catches it; callers that need to distinguish this from other value errors (to
    map it to its own HTTP status, for example) should catch it explicitly and
    before the broader ``ValueError`` case.
    """


def _snapshot_dir(snapshot_id: str) -> Path:
    """Resolve ``snapshot_id`` to its directory under BACKUP_DIR.

    Rejects any snapshot_id that would resolve outside BACKUP_DIR — via ``..``
    traversal, an absolute path, or a symlink escape — before returning. Both the
    backup root and the candidate path are fully resolved (``Path.resolve()``,
    which follows symlinks) so a pre-existing symlink inside BACKUP_DIR pointing
    elsewhere cannot be used to escape it; containment is checked on the resolved
    paths rather than by string-matching ``..`` (INIT-014/SPEC-001).
    """
    if not snapshot_id or not snapshot_id.strip():
        raise SnapshotPathError("snapshot_id must not be empty")
    backup_root = Path(BACKUP_DIR).resolve()
    candidate = (backup_root / snapshot_id).resolve()
    if candidate == backup_root or backup_root not in candidate.parents:
        raise SnapshotPathError(f"Invalid snapshot_id {snapshot_id!r}: resolves outside BACKUP_DIR")
    return candidate


def _resolve_import_path(ndjson_path: str) -> Path:
    """Resolve an import NDJSON path and confine it inside BACKUP_DIR (SEC-2).

    Accepts either a path relative to BACKUP_DIR or an absolute path located
    within BACKUP_DIR. Rejects ``..`` traversal, paths outside BACKUP_DIR, and
    symlinks escaping BACKUP_DIR with :class:`SnapshotPathError`.
    """
    if not ndjson_path or not ndjson_path.strip():
        raise SnapshotPathError("Import path must not be empty")
    backup_root = Path(BACKUP_DIR).resolve()
    raw = Path(ndjson_path)
    candidate = (raw if raw.is_absolute() else (backup_root / raw)).resolve()
    if candidate == backup_root or backup_root not in candidate.parents:
        raise SnapshotPathError(f"Invalid import path {ndjson_path!r}: resolves outside BACKUP_DIR")
    return candidate


def _redact_dsn(dsn: str) -> str:
    """Return a DSN with any embedded password redacted for safe logging (SEC-1)."""
    if not dsn or "://" not in dsn:
        return dsn
    try:
        parsed = urlparse(dsn)
        if parsed.password is None:
            return dsn
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        user = f"{parsed.username}:***@" if parsed.username else "***@"
        netloc = f"{user}{host}{port}"
        return parsed._replace(netloc=netloc).geturl()
    except Exception:
        return "<redacted-dsn>"


def _strip_dsn_password(dsn: str) -> str:
    """Strip password from a Postgres DSN so credentials stay in PGPASSWORD env only."""
    if not dsn or "://" not in dsn:
        return dsn
    try:
        parsed = urlparse(dsn)
        if parsed.password is None:
            return dsn
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        user = f"{parsed.username}@" if parsed.username else ""
        netloc = f"{user}{host}{port}"
        return parsed._replace(netloc=netloc).geturl()
    except Exception:
        return dsn


def _ensure_backup_dir() -> None:
    os.makedirs(BACKUP_DIR, exist_ok=True)


def _qdrant_http(method: str, path: str, **kwargs) -> httpx.Response:
    """Synchronous Qdrant REST call with generous timeout for snapshot ops."""
    url = f"{QDRANT_URL}{path}"
    with httpx.Client(timeout=300) as client:
        resp = getattr(client, method)(url, **kwargs)
        resp.raise_for_status()
        return resp


def _collection_point_count(collection_name: str) -> int:
    try:
        resp = _qdrant_http("get", f"/collections/{collection_name}")
        return resp.json().get("result", {}).get("points_count", 0)
    except Exception:
        return -1


# ── Snapshot creation ────────────────────────────────────────────────────────


def create_snapshot(label: str = "") -> dict:
    """Create a full backup snapshot. Returns summary dict with snapshot_id and paths."""
    _ensure_backup_dir()
    ts = datetime.now(UTC)
    snapshot_id = ts.strftime("%Y%m%dT%H%M%SZ")
    if label:
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        snapshot_id = f"{snapshot_id}_{safe_label}"

    snap_dir = _snapshot_dir(snapshot_id)
    os.makedirs(snap_dir, exist_ok=True)
    t0 = time.monotonic()

    errors: list[str] = []
    collection_info: dict[str, dict] = {}

    colls = collections_for_query("")
    for coll in colls:
        try:
            info = _backup_qdrant_collection(coll, snap_dir)
            collection_info[coll] = info
        except Exception as e:
            msg = f"Qdrant snapshot failed for '{coll}': {e}"
            logger.error(msg)
            errors.append(msg)

    _is_pg = (GRAPH_BACKEND or "sqlite").lower() == "postgres"

    if _is_pg:
        try:
            _backup_postgres(snap_dir)
        except Exception as e:
            msg = f"Postgres backup failed: {e}"
            logger.error(msg)
            errors.append(msg)
    else:
        try:
            _backup_sqlite(snap_dir)
        except Exception as e:
            msg = f"SQLite backup failed: {e}"
            logger.error(msg)
            errors.append(msg)

    if BACKUP_INCLUDE_FILES and os.path.isdir(MEMORY_ROOT):
        try:
            _backup_memory_files(snap_dir)
        except Exception as e:
            msg = f"Memory files backup failed: {e}"
            logger.warning(msg)
            errors.append(msg)

    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "archivist_version": ARCHIVIST_VERSION,
        "snapshot_id": snapshot_id,
        "label": label,
        "created_at": ts.isoformat(),
        "vector_dim": VECTOR_DIM,
        "graph_backend": (GRAPH_BACKEND or "sqlite").lower(),
        "collections": collection_info,
        "sqlite_backed_up": os.path.isfile(snap_dir / "graph.db"),
        "postgres_backed_up": os.path.isfile(snap_dir / "graph.pgdump"),
        "files_backed_up": os.path.isfile(snap_dir / "memories.tar.gz"),
        "errors": errors,
        "elapsed_ms": elapsed_ms,
    }
    with open(snap_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(
        "Snapshot created: %s (%d collections, %.1fms, %d errors)",
        snapshot_id,
        len(collection_info),
        elapsed_ms,
        len(errors),
    )
    return manifest


_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _validate_collection_name(collection_name: str) -> str:
    """Validate a Qdrant collection name before embedding in a URL path (INIT-038/SPEC-003)."""
    if (
        not isinstance(collection_name, str)
        or not _COLLECTION_NAME_RE.fullmatch(collection_name)
        or ".." in collection_name
    ):
        raise SnapshotPathError(f"Invalid Qdrant collection name: {collection_name!r}")
    return collection_name


def _resolve_snapshot_member(snap_dir: Path, member: str) -> Path:
    """Resolve a manifest-referenced file strictly inside ``snap_dir`` (INIT-038/SPEC-003)."""
    if not isinstance(member, str) or not member or "\x00" in member:
        raise SnapshotPathError(f"Invalid snapshot member path: {member!r}")
    member_path = Path(member)
    if member_path.is_absolute():
        raise SnapshotPathError(f"Absolute snapshot member path rejected: {member!r}")
    candidate = snap_dir / member_path
    if candidate.is_symlink():
        raise SnapshotPathError(f"Symlink snapshot member rejected: {member!r}")
    resolved_dir = snap_dir.resolve()
    resolved_candidate = candidate.resolve()
    try:
        resolved_candidate.relative_to(resolved_dir)
    except ValueError as exc:
        raise SnapshotPathError(f"Snapshot member escapes snapshot directory: {member!r}") from exc
    return resolved_candidate


def _backup_qdrant_collection(collection_name: str, snap_dir: Path) -> dict:
    """Create and download a Qdrant snapshot for a single collection."""
    _validate_collection_name(collection_name)
    encoded_coll = quote(collection_name, safe="")
    point_count = _collection_point_count(collection_name)

    resp = _qdrant_http("post", f"/collections/{encoded_coll}/snapshots")
    snap_info = resp.json().get("result", {})
    snap_name = snap_info.get("name", "")

    if not snap_name:
        raise RuntimeError(f"Qdrant returned no snapshot name for '{collection_name}'")

    encoded_snap = quote(str(snap_name), safe="")
    dl_url = f"/collections/{encoded_coll}/snapshots/{encoded_snap}"
    dl_resp = _qdrant_http("get", dl_url)

    out_path = _resolve_snapshot_member(snap_dir, f"qdrant_{collection_name}.snapshot")
    with open(out_path, "wb") as f:
        f.write(dl_resp.content)

    try:
        _qdrant_http("delete", dl_url)
    except Exception as exc:
        logger.debug("Failed to delete temporary Qdrant snapshot %s: %s", snap_name, exc)

    size_bytes = out_path.stat().st_size
    logger.info(
        "Qdrant snapshot: %s — %d points, %.1f MB",
        collection_name,
        point_count,
        size_bytes / (1024 * 1024),
    )
    return {
        "points": point_count,
        "snapshot_file": out_path.name,
        "size_bytes": size_bytes,
    }


def _backup_sqlite(snap_dir: Path) -> None:
    """Online backup of SQLite graph.db using the backup API."""
    if not os.path.isfile(SQLITE_PATH):
        logger.warning("SQLite database not found at %s — skipping", SQLITE_PATH)
        return

    dest_path = str(snap_dir / "graph.db")
    source = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
    dest = sqlite3.connect(dest_path)
    try:
        source.backup(dest)
    finally:
        dest.close()
        source.close()

    size_bytes = os.path.getsize(dest_path)
    logger.info("SQLite backup: %.1f MB", size_bytes / (1024 * 1024))


def _pg_env() -> dict[str, str]:
    """Build a minimal environment for pg_dump / psql from DATABASE_URL.

    Parses ``postgresql://user:password@host:port/dbname`` and sets the
    standard ``PG*`` env variables.  Any component that is absent in the URL
    is omitted so that pg_dump falls back to its own defaults (unix socket,
    current user, etc.).
    """
    env = os.environ.copy()
    if not DATABASE_URL:
        return env

    try:
        parsed = urlparse(DATABASE_URL)
        if parsed.hostname:
            env["PGHOST"] = parsed.hostname
        if parsed.port:
            env["PGPORT"] = str(parsed.port)
        if parsed.username:
            env["PGUSER"] = parsed.username
        if parsed.password:
            env["PGPASSWORD"] = parsed.password
        # Path starts with '/' so strip leading slash to get dbname
        if parsed.path and parsed.path.lstrip("/"):
            env["PGDATABASE"] = parsed.path.lstrip("/")
    except Exception as exc:
        logger.warning("Could not parse DATABASE_URL for pg env: %s", exc)

    return env


def _backup_postgres(snap_dir: Path) -> None:
    """Dump PostgreSQL database to a custom-format ``pg_dump`` archive.

    The output file is ``graph.pgdump`` inside the snapshot directory.
    Uses ``pg_dump --format=custom`` which produces a compressed binary
    archive that ``pg_restore`` can reload selectively.

    Raises:
        RuntimeError: if ``pg_dump`` exits with a non-zero status.
        FileNotFoundError: if ``pg_dump`` is not on PATH.
    """
    dest_path = snap_dir / "graph.pgdump"
    pg_env = _pg_env()

    cmd = [
        "pg_dump",
        "--format=custom",
        "--no-password",
        f"--file={dest_path}",
    ]
    # Pass DSN without password on argv (PGPASSWORD is supplied via pg_env) so
    # credentials never appear in process listings or logs (SEC-1).
    if DATABASE_URL:
        cmd.append(_strip_dsn_password(DATABASE_URL))

    logger.info("Running: %s", " ".join(_redact_dsn(str(c)) for c in cmd))
    result = subprocess.run(
        cmd,
        env=pg_env,
        capture_output=True,
        text=True,
        timeout=600,  # 10 minutes
    )
    if result.returncode != 0:
        raise RuntimeError(f"pg_dump failed (exit {result.returncode}):\n{result.stderr}")

    size_bytes = dest_path.stat().st_size
    logger.info("Postgres backup: %.1f MB → %s", size_bytes / (1024 * 1024), dest_path.name)


def _restore_postgres(backup_path: Path) -> None:
    """Restore a PostgreSQL database from a ``pg_dump`` custom-format archive.

    Uses ``pg_restore --clean --if-exists`` to drop and recreate all objects,
    making the restore idempotent against a pre-existing database.

    Args:
        backup_path: Path to the ``graph.pgdump`` file.

    Raises:
        RuntimeError: if ``pg_restore`` exits with a non-zero status.
        FileNotFoundError: if ``pg_restore`` is not on PATH or backup missing.
    """
    if not backup_path.is_file():
        raise FileNotFoundError(f"Postgres backup file not found: {backup_path}")

    pg_env = _pg_env()

    cmd = [
        "pg_restore",
        "--clean",
        "--if-exists",
        "--no-password",
    ]
    if DATABASE_URL:
        cmd += ["--dbname", _strip_dsn_password(DATABASE_URL)]
    cmd.append(str(backup_path))

    logger.info("Running: %s", " ".join(_redact_dsn(str(c)) for c in cmd))
    result = subprocess.run(
        cmd,
        env=pg_env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    # pg_restore exits 1 for warnings (e.g. object doesn't exist for --clean);
    # treat exit > 1 as a hard failure.
    if result.returncode > 1:
        raise RuntimeError(f"pg_restore failed (exit {result.returncode}):\n{result.stderr}")
    if result.returncode == 1:
        logger.warning("pg_restore completed with warnings:\n%s", result.stderr)

    logger.info("Postgres database restored from %s", backup_path.name)


def _backup_memory_files(snap_dir: Path) -> None:
    """Create a tarball of MEMORY_ROOT markdown files."""
    tar_path = str(snap_dir / "memories.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for root, _dirs, files in os.walk(MEMORY_ROOT):
            for fname in files:
                if fname.endswith(".md"):
                    full = os.path.join(root, fname)
                    arcname = os.path.relpath(full, MEMORY_ROOT)
                    tar.add(full, arcname=arcname)
    size_bytes = os.path.getsize(tar_path)
    logger.info("Memory files backup: %.1f MB", size_bytes / (1024 * 1024))


# ── Snapshot listing ─────────────────────────────────────────────────────────


def list_snapshots() -> list[dict]:
    """List all available snapshots sorted newest-first."""
    _ensure_backup_dir()
    snapshots = []
    backup_path = Path(BACKUP_DIR)
    if not backup_path.is_dir():
        return []

    for entry in sorted(backup_path.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        if manifest_path.is_file():
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                total_points = sum(
                    c.get("points", 0) for c in manifest.get("collections", {}).values()
                )
                total_size = sum(
                    c.get("size_bytes", 0) for c in manifest.get("collections", {}).values()
                )
                if manifest.get("sqlite_backed_up"):
                    db_path = entry / "graph.db"
                    if db_path.is_file():
                        total_size += db_path.stat().st_size
                if manifest.get("postgres_backed_up"):
                    pg_path = entry / "graph.pgdump"
                    if pg_path.is_file():
                        total_size += pg_path.stat().st_size
                snapshots.append(
                    {
                        "snapshot_id": manifest.get("snapshot_id", entry.name),
                        "label": manifest.get("label", ""),
                        "created_at": manifest.get("created_at", ""),
                        "graph_backend": manifest.get("graph_backend", "sqlite"),
                        "collections": len(manifest.get("collections", {})),
                        "total_points": total_points,
                        "total_size_mb": round(total_size / (1024 * 1024), 2),
                        "sqlite": manifest.get("sqlite_backed_up", False),
                        "postgres": manifest.get("postgres_backed_up", False),
                        "files": manifest.get("files_backed_up", False),
                        "errors": len(manifest.get("errors", [])),
                    }
                )
            except (json.JSONDecodeError, OSError):
                snapshots.append(
                    {
                        "snapshot_id": entry.name,
                        "label": "",
                        "created_at": "",
                        "error": "corrupt manifest",
                    }
                )
    return snapshots


# ── Snapshot restore ─────────────────────────────────────────────────────────


def restore_snapshot(
    snapshot_id: str,
    target: str = "all",
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> dict:
    """Restore from a snapshot directory.

    Args:
        snapshot_id: The snapshot directory name under BACKUP_DIR.
        target: What to restore — "all", "qdrant", or "sqlite".
        loop: The caller's running event loop, captured via
            ``asyncio.get_running_loop()`` *before* dispatching this (synchronous,
            potentially multi-minute) function through ``asyncio.to_thread()``.
            Required only for the "all"/"sqlite" targets on a SQLite backend
            (INIT-022/SPEC-002, fixes C2) — ``_restore_sqlite()`` runs inside the
            worker thread ``to_thread`` spawns and has no event loop of its own,
            so it needs this reference to schedule its write-lock-guarded restore
            back onto the loop that is still running while this thread executes.

    Returns summary of restored components.

    Raises:
        SnapshotPathError: if snapshot_id would resolve outside BACKUP_DIR.
        FileNotFoundError: if the snapshot's manifest.json is missing.
    """
    snap_dir = _snapshot_dir(snapshot_id)
    manifest_path = snap_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot '{snapshot_id}' not found or missing manifest")

    with open(manifest_path) as f:
        manifest = json.load(f)

    if manifest.get("vector_dim") and manifest["vector_dim"] != VECTOR_DIM:
        raise ValueError(
            f"Vector dimension mismatch: snapshot has {manifest['vector_dim']}-dim "
            f"but current config is {VECTOR_DIM}-dim"
        )

    t0 = time.monotonic()
    restored: dict[str, object] = {"snapshot_id": snapshot_id}
    errors: list[str] = []

    if target in ("all", "qdrant"):
        for coll, info in manifest.get("collections", {}).items():
            # INIT-038/SPEC-003 (SECFIND-019): validate collection name and confine
            # manifest snapshot_file strictly under snap_dir before opening/uploading.
            _validate_collection_name(coll)
            raw_snap_file = info.get("snapshot_file", "") if isinstance(info, dict) else ""
            snap_file = _resolve_snapshot_member(snap_dir, raw_snap_file)
            if snap_file.is_file():
                try:
                    _restore_qdrant_collection(coll, snap_file)
                    restored[f"qdrant_{coll}"] = "restored"
                except Exception as e:
                    msg = f"Qdrant restore failed for '{coll}': {e}"
                    logger.error(msg)
                    errors.append(msg)
            else:
                errors.append(f"Snapshot file missing for collection '{coll}'")

    if target in ("all", "sqlite"):
        _snap_backend = manifest.get("graph_backend", "sqlite").lower()
        if _snap_backend == "postgres":
            pg_backup = snap_dir / "graph.pgdump"
            if pg_backup.is_file():
                try:
                    _restore_postgres(pg_backup)
                    restored["postgres"] = "restored"
                except Exception as e:
                    msg = f"Postgres restore failed: {e}"
                    logger.error(msg)
                    errors.append(msg)
            else:
                errors.append("Postgres backup file (graph.pgdump) not found in snapshot")
        else:
            db_backup = snap_dir / "graph.db"
            if db_backup.is_file():
                try:
                    if loop is None:
                        raise RuntimeError(
                            "restore_snapshot(target='sqlite'/'all') requires "
                            "loop=asyncio.get_running_loop(), captured by the "
                            "caller before dispatching via asyncio.to_thread()"
                        )
                    _restore_sqlite(db_backup, loop)
                    restored["sqlite"] = "restored"
                except Exception as e:
                    msg = f"SQLite restore failed: {e}"
                    logger.error(msg)
                    errors.append(msg)
            else:
                errors.append("SQLite backup file not found in snapshot")

    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
    restored["elapsed_ms"] = elapsed_ms
    restored["errors"] = errors
    logger.info("Restore complete: %s (%.1fms, %d errors)", snapshot_id, elapsed_ms, len(errors))
    return restored


def _restore_qdrant_collection(collection_name: str, snapshot_file: Path) -> None:
    """Upload a snapshot file to restore a Qdrant collection."""
    _validate_collection_name(collection_name)
    encoded_coll = quote(collection_name, safe="")
    with open(snapshot_file, "rb") as f:
        _qdrant_http(
            "post",
            f"/collections/{encoded_coll}/snapshots/upload",
            files={"snapshot": (snapshot_file.name, f, "application/octet-stream")},
            params={"priority": "snapshot"},
        )
    logger.info("Qdrant collection '%s' restored from snapshot", collection_name)


def _restore_sqlite(backup_path: Path, loop: asyncio.AbstractEventLoop) -> None:
    """Restore SQLite from a backup file using the backup API.

    Runs inside the worker thread that ``asyncio.to_thread()`` spawns for
    ``restore_snapshot()`` (INIT-022/SPEC-002, fixes C2) — this function itself
    has no running event loop, so ``loop`` (the caller's original loop, still
    running while this thread executes) is required to schedule the write-lock
    acquisition and backup back onto it; ``future.result()`` then blocks this
    worker thread, not the loop, until that finishes.
    """

    async def _acquire_and_restore() -> None:
        async with _get_graph_write_lock():
            source = sqlite3.connect(str(backup_path))
            dest = sqlite3.connect(SQLITE_PATH)
            try:
                source.backup(dest)
            finally:
                dest.close()
                source.close()

    future = asyncio.run_coroutine_threadsafe(_acquire_and_restore(), loop)
    future.result(timeout=120)
    logger.info("SQLite database restored from %s", backup_path.name)


# ── Snapshot deletion / pruning ──────────────────────────────────────────────


def delete_snapshot(snapshot_id: str) -> bool:
    """Delete a snapshot directory. Returns True if deleted.

    Raises:
        SnapshotPathError: if snapshot_id would resolve outside BACKUP_DIR.
    """
    snap_dir = _snapshot_dir(snapshot_id)
    if not snap_dir.is_dir():
        return False
    shutil.rmtree(snap_dir)
    logger.info("Deleted snapshot: %s", snapshot_id)
    return True


def prune_snapshots(keep: int = 0) -> list[str]:
    """Remove old snapshots, keeping the most recent ``keep`` snapshots.

    Returns list of pruned snapshot IDs.
    """
    keep = keep or BACKUP_RETENTION_COUNT
    all_snaps = list_snapshots()
    if len(all_snaps) <= keep:
        return []

    to_prune = all_snaps[keep:]
    pruned = []
    for snap in to_prune:
        sid = snap["snapshot_id"]
        if delete_snapshot(sid):
            pruned.append(sid)

    if pruned:
        logger.info("Pruned %d old snapshots (kept %d)", len(pruned), keep)
    return pruned


# ── Per-agent export / import (NDJSON) ───────────────────────────────────────


def export_agent(
    agent_id: str,
    output_dir: str = "",
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> dict:
    """Export all memories for a single agent to NDJSON.

    Scrolls Qdrant for all points matching agent_id, writes one JSON line per
    point (id, vector, payload). Also exports matching SQLite graph rows.

    Returns summary with path and counts.
    """
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    out_dir = Path(output_dir) if output_dir else Path(BACKUP_DIR) / "exports"
    os.makedirs(out_dir, exist_ok=True)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_agent = "".join(c if c.isalnum() or c in "-_" else "_" for c in agent_id)
    filename = f"agent_{safe_agent}_{ts}.ndjson"
    out_path = out_dir / filename

    from archivist.core.config import is_qdrant_enabled

    total_points = 0
    qdrant_enabled = is_qdrant_enabled()
    if qdrant_enabled:
        from archivist.storage.qdrant import qdrant_client as get_client

        client = get_client()
        agent_filter = Filter(
            must=[FieldCondition(key="agent_id", match=MatchValue(value=agent_id))]
        )
        colls = collections_for_query("")
    else:
        client = None
        agent_filter = None
        colls = []

    with open(out_path, "w", encoding="utf-8") as f:
        for coll in colls:
            offset = None
            while True:
                try:
                    assert client is not None and agent_filter is not None
                    results, next_offset = client.scroll(
                        collection_name=coll,
                        scroll_filter=agent_filter,
                        limit=100,
                        offset=offset,
                        with_payload=True,
                        with_vectors=True,
                    )
                except Exception as e:
                    logger.warning("Scroll failed for %s (offset=%s): %s", coll, offset, e)
                    break

                for point in results:
                    vec = point.vector
                    vector_val = (
                        vec if isinstance(vec, list) else (list(vec) if vec is not None else [])
                    )
                    record = {
                        "id": str(point.id),
                        "collection": coll,
                        "vector": vector_val,
                        "payload": dict(point.payload) if point.payload else {},
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_points += 1

                if next_offset is None:
                    break
                offset = next_offset

    graph_rows = _export_agent_graph(agent_id, out_dir, safe_agent, ts, loop=loop)

    size_bytes = out_path.stat().st_size
    summary: dict[str, Any] = {
        "agent_id": agent_id,
        "file": str(out_path),
        "points": total_points,
        "graph_rows": graph_rows,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }
    if not qdrant_enabled:
        summary["qdrant"] = "disabled"
    logger.info("Agent export: %s — %d points, %d graph rows", agent_id, total_points, graph_rows)
    return summary


def _export_agent_graph(
    agent_id: str,
    out_dir: Path,
    safe_agent: str,
    ts: str,
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> int:
    """Export agent-related graph data (entities, facts) to NDJSON.

    Uses the async pool so the export works correctly for both SQLite and
    Postgres backends without needing a direct sqlite3 connection.
    """
    graph_path = out_dir / f"agent_{safe_agent}_{ts}_graph.ndjson"
    count = 0

    async def _run() -> int:
        from archivist.storage.sqlite_pool import pool

        rows_written = 0
        async with pool.read() as conn:
            with open(graph_path, "w", encoding="utf-8") as f:
                for row in await conn.fetchall(
                    "SELECT * FROM facts WHERE agent_id = ? ORDER BY created_at",
                    (agent_id,),
                ):
                    f.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
                    rows_written += 1

                for row in await conn.fetchall(
                    "SELECT mc.* FROM memory_chunks mc WHERE mc.agent_id = ?",
                    (agent_id,),
                ):
                    record = dict(row)
                    record["_table"] = "memory_chunks"
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    rows_written += 1
        return rows_written

    try:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if loop is not None:
            if running_loop is loop:
                raise RuntimeError(
                    "_export_agent_graph called synchronously on the running event loop; "
                    "offload export_agent via asyncio.to_thread(..., loop=loop)"
                )
            future = asyncio.run_coroutine_threadsafe(_run(), loop)
            count = future.result(timeout=120)
        elif running_loop is not None:
            raise RuntimeError(
                "_export_agent_graph called synchronously on a running event loop; "
                "offload export_agent via asyncio.to_thread(..., loop=loop)"
            )
        else:
            count = asyncio.run(_run())
    except Exception as exc:
        logger.warning("_export_agent_graph pool query failed, falling back to sqlite3: %s", exc)
        # Fallback for SQLite-only deployments where the pool may not be initialized
        if (GRAPH_BACKEND or "sqlite").lower() != "postgres" and os.path.isfile(SQLITE_PATH):
            conn_s = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
            conn_s.row_factory = sqlite3.Row
            try:
                with open(graph_path, "w", encoding="utf-8") as f:
                    for row in conn_s.execute(
                        "SELECT * FROM facts WHERE agent_id = ? ORDER BY created_at", (agent_id,)
                    ):
                        f.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
                        count += 1
                    for row in conn_s.execute(
                        "SELECT mc.* FROM memory_chunks mc WHERE mc.agent_id = ?", (agent_id,)
                    ):
                        record = dict(row)
                        record["_table"] = "memory_chunks"
                        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                        count += 1
            finally:
                conn_s.close()

    return count


async def _run_fts_upserts(fts_pending: list[dict[str, Any]]) -> None:
    """Upsert all queued FTS-chunk records in a single event loop run.

    Called once via ``asyncio.run(...)`` after ``import_agent()``'s main NDJSON
    loop instead of once per line (INIT-022/SPEC-002, fixes M15).
    """
    from archivist.storage.graph import upsert_fts_chunk

    for kwargs in fts_pending:
        await upsert_fts_chunk(**kwargs)


def import_agent(
    ndjson_path: str,
    dry_run: bool = False,
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> dict:
    """Import agent memories from an NDJSON export file.

    Upserts points back into Qdrant and rebuilds FTS entries.
    """
    from qdrant_client.models import PointStruct

    from archivist.core.config import BM25_ENABLED
    from archivist.storage.collection_router import ensure_collection

    path = _resolve_import_path(ndjson_path)
    if not path.is_file():
        raise FileNotFoundError(f"Import file not found: {ndjson_path}")

    from archivist.storage.qdrant import qdrant_client as get_client

    client = get_client()

    imported = 0
    failed = 0
    skipped = 0
    # Queued FTS-upsert kwargs, flushed via a single asyncio.run() call after the
    # main loop instead of once per NDJSON line (INIT-022/SPEC-002, fixes M15).
    fts_pending: list[dict[str, Any]] = []
    batch_fts: dict[str, dict[str, Any]] = {}

    with open(path, encoding="utf-8") as f:
        batch: list[tuple[str, PointStruct]] = []

        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed line %d", line_num)
                skipped += 1
                continue

            if "_table" in record:
                skipped += 1
                continue

            point_id = record.get("id", "")
            vector = record.get("vector", [])
            payload = record.get("payload", {})

            if not point_id or not vector:
                skipped += 1
                continue

            if not dry_run:
                target_coll = ensure_collection(payload.get("namespace", "")) or record.get(
                    "collection", QDRANT_COLLECTION
                )
                point = PointStruct(id=point_id, vector=vector, payload=payload)
                batch.append((target_coll, point))

                if BM25_ENABLED and payload.get("text"):
                    batch_fts[str(point_id)] = {
                        "qdrant_id": point_id,
                        "text": payload["text"],
                        "file_path": payload.get("file_path", ""),
                        "chunk_index": payload.get("chunk_index", 0),
                        "agent_id": payload.get("agent_id", ""),
                        "namespace": payload.get("namespace", ""),
                        "date": payload.get("date", ""),
                        "memory_type": payload.get("memory_type", "general"),
                    }

                if len(batch) >= 100:
                    ok_ids, batch_failed = _flush_import_batch(client, batch)
                    imported += len(ok_ids)
                    failed += batch_failed
                    for pid in ok_ids:
                        if pid in batch_fts:
                            fts_pending.append(batch_fts[pid])
                    batch.clear()
                    batch_fts.clear()
            else:
                imported += 1

        if batch and not dry_run:
            ok_ids, batch_failed = _flush_import_batch(client, batch)
            imported += len(ok_ids)
            failed += batch_failed
            for pid in ok_ids:
                if pid in batch_fts:
                    fts_pending.append(batch_fts[pid])
            batch_fts.clear()

    fts_rebuilt = 0
    if fts_pending:
        if loop is not None:
            future = asyncio.run_coroutine_threadsafe(_run_fts_upserts(fts_pending), loop)
            future.result(timeout=300)
        else:
            asyncio.run(_run_fts_upserts(fts_pending))
        fts_rebuilt = len(fts_pending)

    summary = {
        "file": str(path),
        "imported": imported,
        "failed": failed,
        "skipped": skipped,
        "fts_rebuilt": fts_rebuilt,
        "dry_run": dry_run,
    }
    logger.info(
        "Agent import: %d points imported, %d failed, %d skipped, %d FTS rebuilt",
        imported,
        failed,
        skipped,
        fts_rebuilt,
    )
    return summary


def _flush_import_batch(client: Any, batch: Sequence[tuple[str, Any]]) -> tuple[list[str], int]:
    """Upsert a batch of points grouped by collection.

    Returns ``(succeeded_point_ids, failed_count)`` so callers only count and
    FTS-index points whose Qdrant upsert actually succeeded (MIN-8).
    """
    by_coll: dict[str, list] = {}
    for coll, point in batch:
        by_coll.setdefault(coll, []).append(point)

    succeeded: list[str] = []
    failed = 0
    for coll, points in by_coll.items():
        try:
            client.upsert(collection_name=coll, points=points)
            succeeded.extend(str(getattr(p, "id", "")) for p in points)
        except Exception as e:
            failed += len(points)
            logger.error("Batch upsert to '%s' failed (%d points): %s", coll, len(points), e)
    return succeeded, failed
