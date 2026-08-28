"""Research tools: web search stub with a provider hook.

KAIROS is designed to run fully offline; live web access is an integration
point, not a dependency. ``web_search_tool`` returns deterministic, clearly
labelled stub results unless a ``provider`` callable is injected — e.g. a
SerpAPI/Bing wrapper — in which case it is used transparently.
"""

from __future__ import annotations

from collections.abc import Callable

from kairos.agents.runtime import ToolSpec

__all__ = ["web_search_tool"]

Provider = Callable[[str, int], list[dict]]


def web_search_tool(provider: Provider | None = None) -> ToolSpec:
    def fn(args: dict, ctx) -> dict:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"error": "query is required"}
        try:
            limit = min(max(int(args.get("limit", 3)), 1), 10)
        except (TypeError, ValueError):
            limit = 3
        if provider is not None:
            return {"query": query, "results": provider(query, limit)}
        return {
            "query": query,
            "results": [],
            "note": (
                "offline stub: no search provider configured. Inject one via "
                "web_search_tool(provider=...) to enable live web search."
            ),
        }

    return ToolSpec(
        "web_search",
        "Search the open web for corroborating reports (offline stub unless a "
        "provider is configured).",
        fn,
        {"query": "search query", "limit": "max results 1-10 (default 3)"},
        capability="web.read",
    )
