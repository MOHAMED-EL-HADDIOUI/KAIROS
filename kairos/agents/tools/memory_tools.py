"""Shared-memory tools: the swarm's scratchpad (Redis-backed in docker mode)."""

from __future__ import annotations

import re

from kairos.agents.runtime import ToolSpec
from kairos.core.interfaces import MemoryStore

__all__ = ["memory_read_tool", "memory_write_tool"]

# LLM-controlled keys are untrusted. Allow only printable, glob-free,
# namespace-prefixed strings; this stops prompt-injected keys from injecting
# wildcards (``*``, ``?``) or escaping the ``kairos:`` prefix into other
# Redis keyspaces.
_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_FORBIDDEN_CHARS = set("*\x00?[")
_ALLOWED_PREFIXES = ("notes:", "hypothesis:", "finding:")


def _validate_key(key: str) -> str | None:
    """Return ``None`` if ``key`` is safe, else an error message."""
    if not key:
        return "key is required"
    if any(c in _FORBIDDEN_CHARS for c in key):
        return f"key contains forbidden char ({sorted(c for c in key if c in _FORBIDDEN_CHARS)})"
    if not _KEY_RE.match(key):
        return "key must match [A-Za-z0-9_.:-]{1,128}"
    if not key.startswith(_ALLOWED_PREFIXES):
        return f"key must start with one of {_ALLOWED_PREFIXES}"
    # Require at least one char after the prefix — bare "notes:" is a wildcard
    # marker, not a real key, and would otherwise let an injected key escape
    # into the top-level "notes:" namespace of the store.
    tail = next((key[len(p):] for p in _ALLOWED_PREFIXES if key.startswith(p)), "")
    if not tail:
        return "key must include a non-empty suffix after the namespace prefix"
    return None


def memory_write_tool(memory: MemoryStore) -> ToolSpec:
    def fn(args: dict, ctx) -> dict:
        key = str(args.get("key", "")).strip()
        err = _validate_key(key)
        if err:
            return {"error": f"invalid key: {err}"}
        if isinstance(args.get("append"), bool) and args["append"]:
            memory.append(key, args.get("value"))
        else:
            memory.set(key, args.get("value"))
        return {"stored": key}

    return ToolSpec(
        "memory_write",
        "Store a finding in the swarm's shared memory. Keys must start with "
        "notes:/hypothesis:/finding: and contain only [A-Za-z0-9_.:-].",
        fn,
        {"key": "memory key (notes:/hypothesis:/finding: prefix required)",
         "value": "JSON-serialisable value",
         "append": "true to append to a list instead of overwriting"},
        capability="memory.write",
    )


def memory_read_tool(memory: MemoryStore) -> ToolSpec:
    def fn(args: dict, ctx) -> dict:
        key = str(args.get("key", "")).strip()
        if not key:
            prefix = str(args.get("prefix", f"notes:{ctx.domain}"))
            return {"keys": memory.keys(prefix)[:50]}
        return {"key": key, "value": memory.get(key)}

    return ToolSpec(
        "memory_read",
        "Read a value from shared memory, or list keys under a prefix when no "
        "key is given.",
        fn,
        {"key": "memory key (omit to list)", "prefix": "key prefix for listing"},
        capability="memory.read",
    )
