from xnch_llm.daemon.tool_calls import parse_tool_calls, render_tools_prompt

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


def test_parse_single_call_strips_markup():
    text = 'Sure.\n<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
    content, calls, skipped = parse_tool_calls(text)
    assert content == "Sure."
    assert calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query": "x"}'},
        }
    ]
    assert skipped == 0


def test_parse_multiple_calls_and_aliases():
    text = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"tool": "b", "args": {"n": 1}}</tool_call>'
    )
    _, calls, _ = parse_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert calls[1]["id"] == "call_1"


def test_parse_mixed_keeps_invalid_block_in_content():
    text = '<tool_call>not json</tool_call><tool_call>{"name": "ok"}</tool_call>'
    content, calls, skipped = parse_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["ok"]
    assert content == "<tool_call>not json</tool_call>"
    assert skipped == 1


def test_parse_malformed_only_keeps_text():
    text = "<tool_call>not json</tool_call>"
    content, calls, skipped = parse_tool_calls(text)
    assert content == text
    assert calls == []
    assert skipped == 1


def test_parse_fenced_json_block():
    text = '<tool_call>```json\n{"name": "a", "arguments": {"x": 1}}\n```</tool_call>'
    content, calls, skipped = parse_tool_calls(text)
    assert content == ""
    assert calls[0]["function"]["name"] == "a"
    assert skipped == 0


def test_parse_string_arguments_decoded():
    _, calls, _ = parse_tool_calls('<tool_call>{"name": "a", "arguments": "{\\"k\\": 2}"}</tool_call>')
    assert calls[0]["function"]["arguments"] == '{"k": 2}'


def test_parse_plain_text_untouched():
    content, calls, skipped = parse_tool_calls("  hello there  ")
    assert content == "  hello there  "
    assert calls == []
    assert skipped == 0


def test_parse_json_protocol_list():
    content, calls, _ = parse_tool_calls('[{"name": "a", "arguments": {"x": 1}}]', protocol="json")
    assert content == ""
    assert calls[0]["function"]["name"] == "a"


def test_parse_json_protocol_non_call_keeps_text():
    content, calls, _ = parse_tool_calls('{"answer": 42}', protocol="json")
    assert content == '{"answer": 42}' and calls == []
