from xnch_llm.daemon.tools import ToolExecutor, run_tool_loop
from xnch_llm.daemon.web import SearchResult, WebToolError


class FakeSearch:
    def __init__(self):
        self.queries = []

    async def search(self, query, k):
        self.queries.append((query, k))
        return [SearchResult(title="T1", url="https://a.example", snippet="S1")]


async def test_execute_web_search_formats_results():
    search = FakeSearch()
    out = await ToolExecutor(search, max_results=3).execute("web_search", {"query": "q"})
    assert search.queries == [("q", 3)]
    assert "T1" in out and "https://a.example" in out and "S1" in out


async def test_execute_unknown_tool_returns_error():
    out = await ToolExecutor(FakeSearch()).execute("nope", {})
    assert out == "error: unknown tool 'nope'"


async def test_execute_search_failure_returns_error():
    class FailingSearch:
        async def search(self, query, k):
            raise WebToolError("search failed: HTTP 429")

    out = await ToolExecutor(FailingSearch()).execute("web_search", {"query": "q"})
    assert out == "error: search failed: HTTP 429"


def _msg(content=None, tool_calls=None):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}
        ]
    }


async def test_loop_executes_tool_then_answers():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return _msg(
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                    }
                ]
            )
        return _msg(content="final")

    content, records = await run_tool_loop(
        complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch())
    )
    assert content == "final"
    assert records[0].name == "web_search"
    assert payloads[1]["messages"][-1]["role"] == "tool"
    assert payloads[1]["messages"][-1]["tool_call_id"] == "t1"


async def test_loop_survives_bad_arguments_and_unknown_tool():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return _msg(
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{not json"},
                    },
                    {
                        "id": "t2",
                        "type": "function",
                        "function": {"name": "nope", "arguments": "{}"},
                    },
                ]
            )
        return _msg(content="ok")

    content, records = await run_tool_loop(
        complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch())
    )
    assert content == "ok"
    assert records[0].result.startswith("error: invalid arguments")
    assert records[1].result == "error: unknown tool 'nope'"


async def test_loop_stops_after_max_rounds_with_final_answer():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if "tools" in payload:
            return _msg(
                tool_calls=[
                    {
                        "id": "t",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                    }
                ]
            )
        return _msg(content="wrapped up")

    content, records = await run_tool_loop(
        complete,
        [{"role": "user", "content": "hi"}],
        ToolExecutor(FakeSearch()),
        max_rounds=2,
    )
    assert content == "wrapped up"
    assert len(records) == 2
    assert "tools" not in payloads[-1]


async def test_loop_strips_leaked_tool_markup():
    async def complete(payload):
        if "tools" in payload:
            return _msg(
                tool_calls=[
                    {
                        "id": "t",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                    }
                ]
            )
        return _msg(
            content="<tool_call>\n<function=fetch_url>\n</function>\n</tool_call>\nDone."
        )

    content, _ = await run_tool_loop(
        complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch()), max_rounds=1
    )
    assert content == "Done."
