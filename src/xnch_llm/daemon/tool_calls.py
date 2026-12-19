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
