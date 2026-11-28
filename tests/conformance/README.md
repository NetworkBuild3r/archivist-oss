# Archivist Language-Agnostic Black-Box Conformance Suite (`SPEC-017`)

This suite verifies the Archivist v3 protocol contract **strictly through external
interfaces** (CLI subprocesses, MCP `stdio` JSON-RPC 2.0, Streamable HTTP `/mcp`,
and REST `/health`, `/metrics`, `/admin/*`). It contains **zero imports from
`archivist.*`** (enforced by `test_blackbox_import_guard.py`).

A Stage 2 Rust binary/server can be verified against this exact suite without
changing a single test by overriding the target environment variables:

```bash
# Default (tests the Python Stage 1A implementation):
pytest tests/conformance/ -v

# Point at a Stage 2 Rust binary:
ARCHIVIST_BIN="/path/to/archivist-rs" \
ARCHIVIST_MCP_CMD="/path/to/archivist-rs mcp" \
ARCHIVIST_DAEMON_CMD="/path/to/archivist-rs daemon" \
ARCHIVIST_HTTP_CMD="/path/to/archivist-rs serve --host 127.0.0.1 --port {port}" \
pytest tests/conformance/ -v

# Or point HTTP conformance tests at an already-running server:
ARCHIVIST_HTTP_URL="http://127.0.0.1:3100" \
ARCHIVIST_HTTP_API_KEY="mcp-key" \
ARCHIVIST_HTTP_ADMIN_API_KEY="admin-key" \
pytest tests/conformance/test_http_rest_contract.py -v
```
