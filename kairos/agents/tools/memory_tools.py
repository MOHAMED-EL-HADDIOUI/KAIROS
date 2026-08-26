"""Shared-memory tools: the swarm's scratchpad (Redis-backed in docker mode)."""

from __future__ import annotations

from kairos.agents.runtime import ToolSpec
from kairos.core.interfaces import MemoryStore

__all__ = ["memory_read_tool", "memory_write_tool"]


def memory_write_tool(memory: MemoryStore) -> ToolSpec:
    def fn(args: dict, ctx) -> dict:
        key = str(args.get("key", "")).strip()
        if not key:
            return {"error": "key is required"}
        if not key.startswith(("notes:", "hypothesis:", "finding:")):
            # namespace agent writes so agents can't clobber platform state
            key = f"notes:{ctx.domain}:{key}"
        if isinstance(args.get("append"), bool) and args["append"]:
            memory.append(key, args.get("value"))
        else:
            memory.set(key, args.get("value"))
        return {"stored": key}

    return ToolSpec(
        "memory_write",
        "Store a finding in the swarm's shared memory. Keys are namespaced "
        "automatically (notes:/hypothesis:/finding: prefixes are kept as-is).",
        fn,
        {"key": "memory key", "value": "JSON-serialisable value",
         "append": "true to append to a list instead of overwriting"},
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
    )
