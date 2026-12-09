import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .web import WebSearchProvider, WebToolError, fetch_url

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web and return result titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a public web page and return its text content.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "http(s) URL to read"}},
                "required": ["url"],
            },
        },
    },
]

ChatCompleter = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: str


_TOOL_MARKUP = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _clean_content(content: str) -> str:
    return _TOOL_MARKUP.sub("", content).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[truncated]"


class ToolExecutor:
    def __init__(
        self,
        search: WebSearchProvider,
        max_results: int = 5,
        max_result_chars: int = 4000,
    ) -> None:
        self._search = search
        self._max_results = max_results
        self._max_result_chars = max_result_chars

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in ("web_search", "fetch_url"):
            return f"error: unknown tool '{name}'"
        try:
            if name == "web_search":
                query = str(arguments.get("query") or "").strip()
                if not query:
                    return "error: 'query' is required"
                results = await self._search.search(query, self._max_results)
                if not results:
                    return "no results"
                return "\n".join(
                    f"{index}. {result.title} - {result.url}\n   {result.snippet}"
                    for index, result in enumerate(results, 1)
                )
            url = str(arguments.get("url") or "").strip()
            if not url:
                return "error: 'url' is required"
            return _truncate(await fetch_url(url), self._max_result_chars)
        except WebToolError as exc:
            return f"error: {exc}"


async def run_tool_loop(
    complete: ChatCompleter,
    messages: list[dict[str, Any]],
    executor: ToolExecutor,
    *,
    max_rounds: int = 3,
) -> tuple[str, list[ToolCallRecord]]:
    conversation = list(messages)
    records: list[ToolCallRecord] = []
    for _round in range(max_rounds):
        reply = await complete(
            {"messages": conversation, "tools": TOOL_SCHEMAS, "stream": False}
        )
        message = reply["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return _clean_content(message.get("content") or ""), records
        conversation.append(message)
        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            try:
                parsed = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                parsed = None
            if not isinstance(parsed, dict):
                arguments: dict[str, Any] = {}
                result = f"error: invalid arguments for {name}"
            else:
                arguments = parsed
                result = await executor.execute(name, arguments)
            records.append(ToolCallRecord(name=name, arguments=arguments, result=result))
            conversation.append(
                {"role": "tool", "tool_call_id": call.get("id", ""), "content": result}
            )
    reply = await complete({"messages": conversation, "stream": False})
    return _clean_content(reply["choices"][0]["message"].get("content") or ""), records
