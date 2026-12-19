import json
import re
from typing import Any

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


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
) -> tuple[str, list[dict[str, Any]]]:
    if protocol == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text, []
        items = data if isinstance(data, list) else [data]
        pairs = [p for p in map(_normalize_call, items) if p is not None]
        return ("" if pairs else text), _to_openai(pairs)
    pairs = []
    for block in _TOOL_CALL.findall(text):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        norm = _normalize_call(data)
        if norm is not None:
            pairs.append(norm)
    return _TOOL_CALL.sub("", text).strip(), _to_openai(pairs)
