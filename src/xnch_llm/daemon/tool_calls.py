import json
import re
from typing import Any

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def render_tools_prompt(tools: list[dict[str, Any]]) -> str:
    lines = [
        "You can call tools. To call one, reply with exactly:",
        '<tool_call>{"name": "<tool>", "arguments": {<json>}}</tool_call>',
        "Available tools:",
    ]
    for tool in tools:
        fn = tool.get("function", tool)
        name = fn.get("name", "")
        desc = (fn.get("description") or "").strip().split("\n")[0]
        params = json.dumps(fn.get("parameters", {}), separators=(",", ":"))
        lines.append(f"- {name}: {desc} parameters={params}")
    return "\n".join(lines)


def _loads(block: str) -> Any:
    block = block.strip()
    fence = _FENCE.fullmatch(block)
    if fence:
        block = fence.group(1)
    return json.loads(block)


def _normalize_call(data: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("tool")
    args = data.get("arguments", data.get("args", {}))
    if not isinstance(name, str) or not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return name, args


def _to_openai(pairs: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(pairs)
    ]


def parse_tool_calls(
    text: str, protocol: str = "hermes_xml"
) -> tuple[str, list[dict[str, Any]], int]:
    """Split model output into leftover content, normalized calls and a skipped count.

    Blocks that fail to parse are left in content; ``skipped`` is how many.
    """
    if protocol == "json":
        try:
            data = _loads(text)
        except json.JSONDecodeError:
            return text, [], 0
        items = data if isinstance(data, list) else [data]
        json_pairs = [p for p in map(_normalize_call, items) if p is not None]
        return ("" if json_pairs else text), _to_openai(json_pairs), 0
    pairs: list[tuple[str, dict[str, Any]]] = []
    parts: list[str] = []
    last = 0
    skipped = 0
    for match in _TOOL_CALL.finditer(text):
        try:
            norm = _normalize_call(_loads(match.group(1)))
        except json.JSONDecodeError:
            norm = None
        if norm is None:
            skipped += 1
            continue
        pairs.append(norm)
        parts.append(text[last : match.start()])
        last = match.end()
    if not pairs:
        return text, [], skipped
    parts.append(text[last:])
    return "".join(parts).strip(), _to_openai(pairs), skipped
