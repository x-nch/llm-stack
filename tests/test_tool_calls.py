from xnch_llm.daemon.tool_calls import render_tools_prompt

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web.\nReturns titles and URLs.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
]


def test_render_includes_name_description_and_params():
    text = render_tools_prompt(TOOLS)
    assert "web_search" in text
    assert "Search the web." in text
    assert '"query"' in text
    assert "<tool_call>" in text
    assert "Returns titles" not in text  # first description line only


def test_render_accepts_bare_function_dicts():
    text = render_tools_prompt([TOOLS[0]["function"]])
    assert "web_search" in text
