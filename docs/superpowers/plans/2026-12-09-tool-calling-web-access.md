# Tool Calling + Web Access Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every chat-capable model in the stack optional tool calling with real web access (`web_search` + `fetch_url`), executed by the daemon in an agent loop, exposed via `POST /chat` `"tools": true`, CLI `--web`, and a UI checkbox.

**Architecture:** The daemon owns the loop: it posts OpenAI-style `tools` schemas to the model's llama-server, executes returned tool calls against a pluggable search provider and a guarded HTTP fetcher, appends `role: tool` messages, and iterates (max 3 rounds) before returning the final answer plus a tool-call trace. No new services; DDG is the default backend with SearxNG/Tavily selectable in `settings.yaml`.

**Tech Stack:** Python 3.12, FastAPI, httpx (async), stdlib `html.parser`/`urllib.parse`/`ipaddress`, pytest + pytest-asyncio, ruff, mypy strict.

**Spec:** `docs/superpowers/specs/2026-12-08-llm-stack-orchestrator-design.md` (extends §10 REST and §12 UI; the "no web tools" limitation is lifted by this plan)

## Global Constraints

- No GPU/VRAM use: tools run in the daemon on CPU and network only; VRAM guard untouched.
- Never signal processes we didn't spawn; never touch other checkouts/services on the box.
- No git commits unless explicitly asked.
- Quality gates: `.venv/bin/ruff check .`, `.venv/bin/mypy src/` (strict), `.venv/bin/pytest`.
- All tests run without GPU and without real network (fake completer, `httpx.MockTransport`, fixture HTML).
- `/chat` behavior is unchanged when `tools` is false.
- The event loop must stay responsive during tool rounds (async httpx only, no `requests`).

## Review Focus

1. **SSRF in `fetch_url`**: loopback/private/link-local (incl. `169.254.169.254`), non-http schemes, and *redirects* to such targets must be refused. A model can be tricked into fetching the daemon itself (`127.0.0.1:8765`) or internal services.
2. **Prompt injection via fetched content**: web text is untrusted; results are delimited, truncated, and never executed or written to disk.
3. **Runaway loops / token blowup**: `max_rounds`, per-result truncation, and a final no-tools completion.
4. **Malformed tool calls**: invalid JSON arguments, unknown tool names, non-dict arguments → a `role: tool` error string, never a 500.
5. **Search provider failure**: DDG rate-limits or changes layout → tool error string; the chat still completes with the model's answer.

---

### Task 1: Web settings + search providers

**Files:**
- Modify: `src/xnch_llm/config.py` (add `WebSettings`, `Settings.web`)
- Modify: `config/settings.yaml`
- Create: `src/xnch_llm/daemon/web.py`
- Test: `tests/test_web.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `WebSettings(provider: str = "duckduckgo", searxng_url: str = "", tavily_api_key: str = "", max_results: int = 5, fetch_timeout_s: float = 15.0, max_fetch_bytes: int = 2_000_000)`
  - `SearchResult(title: str, url: str, snippet: str)` (frozen dataclass)
  - `WebSearchProvider` protocol: `async def search(self, query: str, k: int) -> list[SearchResult]`
  - `DuckDuckGoSearch(client: httpx.AsyncClient | None = None)`, `SearxNgSearch(base_url: str)`, `TavilySearch(api_key: str)`
  - `make_search_provider(settings: WebSettings) -> WebSearchProvider`
  - `WebToolError(Exception)`

- [ ] **Step 1: Failing config test** (append to `tests/test_config.py`)

```python
def test_web_settings_defaults():
    cfg = load_config(CONFIG_DIR)
    assert cfg.settings.web.provider == "duckduckgo"
    assert cfg.settings.web.max_results == 5
```

- [ ] **Step 2: Run it** `pytest tests/test_config.py::test_web_settings_defaults -v` → FAIL (`AttributeError: web`)

- [ ] **Step 3: Implement `WebSettings`** in `config.py` and add `web: WebSettings = Field(default_factory=WebSettings)` to `Settings`; add to `config/settings.yaml`:

```yaml
web:
  provider: duckduckgo
  searxng_url: ""
  tavily_api_key: ""
  max_results: 5
  fetch_timeout_s: 15
  max_fetch_bytes: 2000000
```

- [ ] **Step 4: Run it** → PASS

- [ ] **Step 5: Failing DDG parse test** (`tests/test_web.py`)

```python
DDG_HTML = """
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2F&amp;rut=abc">Python.org</a>
  <a class="result__snippet">The official home of Python.</a>
</div>
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="https://docs.python.org/3/">Python Docs</a>
  <a class="result__snippet">Tutorials and reference.</a>
</div>
"""

async def test_ddg_parses_results():
    def handler(request):
        return httpx.Response(200, text=DDG_HTML)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = await DuckDuckGoSearch(client=client).search("python", k=5)
    assert [r.title for r in results] == ["Python.org", "Python Docs"]
    assert results[0].url == "https://www.python.org/"
    assert results[1].snippet == "Tutorials and reference."
```

- [ ] **Step 6: Run it** → FAIL (`ImportError: xnch_llm.daemon.web`)

- [ ] **Step 7: Implement `web.py`** search half: `SearchResult`, protocol, `DuckDuckGoSearch` (GET `https://html.duckduckgo.com/html/` with `params={"q": query}`, browser UA header; parse with a stdlib `HTMLParser` collecting `result__a` anchors + following `result__snippet` text; unwrap `uddg` query param from `//duckduckgo.com/l/` redirect links; slice `[:k]`; non-200 → `WebToolError(f"search failed: HTTP {status}")`), `SearxNgSearch` (GET `{base_url}/search` `params={"q": query, "format": "json"}`, map `results` → `SearchResult(title, url, content)`), `TavilySearch` (POST `https://api.tavily.com/search` `json={"api_key": key, "query": query, "max_results": k}`, map `results` → `SearchResult(title, url, content)`), `make_search_provider` dispatching on `settings.provider` (`ValueError` on unknown).

- [ ] **Step 8: Factory tests** (append to `tests/test_web.py`)

```python
def test_make_search_provider_defaults_to_ddg():
    assert isinstance(make_search_provider(WebSettings()), DuckDuckGoSearch)

async def test_searxng_parses_results():
    def handler(request):
        return httpx.Response(200, json={"results": [{"title": "A", "url": "https://a.example", "content": "about a"}]})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = SearxNgSearch("http://127.0.0.1:8888", client=client)
    results = await provider.search("a", k=3)
    assert results == [SearchResult(title="A", url="https://a.example", snippet="about a")]
```

(`SearxNgSearch.__init__(self, base_url: str, client: httpx.AsyncClient | None = None)`; same optional `client` for `TavilySearch`.)

- [ ] **Step 9: Run** `pytest tests/test_web.py tests/test_config.py -v` → all PASS

---

### Task 2: `fetch_url` with SSRF guard + HTML→text

**Files:**
- Modify: `src/xnch_llm/daemon/web.py`
- Test: `tests/test_web.py`

**Interfaces:**
- Produces: `is_public_url(url: str) -> bool`, `html_to_text(html: str) -> str`, `async def fetch_url(url: str, *, timeout_s: float = 15.0, max_bytes: int = 2_000_000, client: httpx.AsyncClient | None = None) -> str`

- [ ] **Step 1: Failing guard tests**

```python
def test_is_public_url_rejects_internal_targets():
    assert not is_public_url("http://127.0.0.1:8765/status")
    assert not is_public_url("http://localhost/")
    assert not is_public_url("http://169.254.169.254/latest/meta-data")
    assert not is_public_url("http://192.168.1.10/")
    assert not is_public_url("file:///etc/passwd")
    assert is_public_url("https://example.com/x")

async def test_fetch_rejects_private_host():
    with pytest.raises(WebToolError, match="not a public"):
        await fetch_url("http://127.0.0.1:8765/status")
```

- [ ] **Step 2: Run** → FAIL

- [ ] **Step 3: Implement `is_public_url`**: scheme must be `http`/`https`; no credentials in URL; resolve host (literal via `ipaddress.ip_address`, else `socket.getaddrinfo` and check *every* address); reject `is_private`, `is_loopback`, `is_link_local`, `is_multicast`, `is_reserved`, `is_unspecified`. Document the accepted DNS-rebinding TOCTOU residual risk in a docstring.

- [ ] **Step 4: Failing fetch tests**

```python
async def test_fetch_strips_html_and_scripts():
    def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body><h1>Hi</h1><script>evil()</script><p>text</p></body></html>",
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    text = await fetch_url("https://example.com/", client=client)
    assert "Hi" in text and "text" in text
    assert "evil()" not in text

async def test_fetch_rejects_redirect_to_private_target():
    def handler(request):
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8765/status"})
        return httpx.Response(200, text="secret")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(WebToolError, match="not a public"):
        await fetch_url("https://example.com/", client=client)

async def test_fetch_caps_response_size():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 5000)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    text = await fetch_url("https://example.com/", max_bytes=1000, client=client)
    assert len(text) <= 1000
    assert text.endswith("[truncated]")
```

- [ ] **Step 5: Run** → FAIL

- [ ] **Step 6: Implement `fetch_url`**: manual redirect loop (max 5 hops), validating `is_public_url` on *every* hop; `follow_redirects=False`; only `text/html`, `text/plain`, `application/json` content types (else `WebToolError`); stream chunks, stop at `max_bytes` and append `[truncated]`; HTML through `html_to_text` (stdlib `HTMLParser` skipping `script`/`style`/`noscript`, collapsing whitespace); `httpx` errors → `WebToolError(f"fetch failed: {exc}")`.

- [ ] **Step 7: Run** `pytest tests/test_web.py -v` → all PASS

---

### Task 3: Tool schemas, executor, and the agent loop

**Files:**
- Create: `src/xnch_llm/daemon/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `WebSearchProvider`, `fetch_url`, `WebToolError` (Tasks 1-2).
- Produces:
  - `TOOL_SCHEMAS: list[dict[str, Any]]` (OpenAI function schemas for `web_search` and `fetch_url`)
  - `ToolCallRecord(name: str, arguments: dict[str, Any], result: str)` (frozen)
  - `ToolExecutor(search: WebSearchProvider, max_results: int = 5, max_result_chars: int = 4000)` with `async def execute(self, name: str, arguments: dict[str, Any]) -> str`
  - `ChatCompleter = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]`
  - `async def run_tool_loop(complete: ChatCompleter, messages: list[dict[str, Any]], executor: ToolExecutor, *, max_rounds: int = 3) -> tuple[str, list[ToolCallRecord]]`

- [ ] **Step 1: Failing executor tests** (`tests/test_tools.py`)

```python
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
```

- [ ] **Step 2: Run** → FAIL (module missing)

- [ ] **Step 3: Implement `ToolExecutor.execute`**: dispatch `web_search` (requires non-empty `query`) and `fetch_url` (requires `url`, result truncated to `max_result_chars` with `[truncated]`); catch `WebToolError` → `f"error: {exc}"`.

- [ ] **Step 4: Run** → PASS

- [ ] **Step 5: Failing loop tests**

```python
def _msg(content=None, tool_calls=None):
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}]}


async def test_loop_executes_tool_then_answers():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return _msg(tool_calls=[{"id": "t1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "x"}'}}])
        return _msg(content="final")

    content, records = await run_tool_loop(complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch()))
    assert content == "final"
    assert records[0].name == "web_search"
    assert payloads[1]["messages"][-1]["role"] == "tool"
    assert payloads[1]["messages"][-1]["tool_call_id"] == "t1"


async def test_loop_survives_bad_arguments_and_unknown_tool():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return _msg(tool_calls=[
                {"id": "t1", "type": "function", "function": {"name": "web_search", "arguments": "{not json"}},
                {"id": "t2", "type": "function", "function": {"name": "nope", "arguments": "{}"}},
            ])
        return _msg(content="ok")

    content, records = await run_tool_loop(complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch()))
    assert content == "ok"
    assert records[0].result.startswith("error: invalid arguments")
    assert records[1].result == "error: unknown tool 'nope'"


async def test_loop_stops_after_max_rounds_with_final_answer():
    payloads = []

    async def complete(payload):
        payloads.append(payload)
        if "tools" in payload:
            return _msg(tool_calls=[{"id": "t", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "x"}'}}])
        return _msg(content="wrapped up")

    content, records = await run_tool_loop(complete, [{"role": "user", "content": "hi"}], ToolExecutor(FakeSearch()), max_rounds=2)
    assert content == "wrapped up"
    assert len(records) == 2
    assert "tools" not in payloads[-1]
```

- [ ] **Step 6: Run** → FAIL

- [ ] **Step 7: Implement `run_tool_loop`**: per round call `complete({"messages": list(messages), "tools": TOOL_SCHEMAS, "stream": False})`; no `tool_calls` → return content; append the assistant message verbatim, then one `{"role": "tool", "tool_call_id": id, "content": result}` per call; after `max_rounds`, call `complete({"messages": ..., "stream": False})` (no tools) and return its content. `TOOL_SCHEMAS` names/params: `web_search {"query": string, required}`, `fetch_url {"url": string, required}`.

- [ ] **Step 8: Run** `pytest tests/test_tools.py -v` → all PASS

---

### Task 4: `/chat` `tools` flag wiring

**Files:**
- Modify: `src/xnch_llm/daemon/app.py`, `tests/fakes/llama-server`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `run_tool_loop`, `ToolExecutor`, `make_search_provider`, `WebSearchProvider`.
- Produces: `ChatRequest.tools: bool = False`; `create_app(orchestrator, config, state, rag=None, search: WebSearchProvider | None = None)`; `/chat` response gains `"tool_calls": [{"name", "arguments", "result"}]` when tools ran; `stream=true` + `tools=true` returns the JSON form (tools imply non-streaming).

- [ ] **Step 1: Extend the fake llama-server** `tests/fakes/llama-server` `do_POST` for `/v1/chat/completions`: if `payload.get("tools")` and no message has `role == "tool"`, respond with a tool call:

```python
tool_calls = [{"id": "call-1", "type": "function",
               "function": {"name": "web_search", "arguments": "{\"query\": \"hi\"}"}}]
body = json.dumps({"choices": [{"message": {"role": "assistant", "content": None,
                                          "tool_calls": tool_calls}}]}).encode()
```

otherwise keep the existing canned answer.

- [ ] **Step 2: Failing API test** (`tests/test_api.py`)

```python
async def test_chat_with_tools_runs_loop(make_client, tmp_path):
    from xnch_llm.daemon.web import SearchResult

    class FakeSearch:
        async def search(self, query, k):
            return [SearchResult(title="T1", url="https://a.example", snippet="S1")]

    client = make_client(search=FakeSearch())
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "ornith", "tools": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == "hello from fake"
    assert data["tool_calls"][0]["name"] == "web_search"
    assert "T1" in data["tool_calls"][0]["result"]
```

(`make_client` factory gains `search=None` and passes it to `create_app`.)

- [ ] **Step 3: Run** → FAIL (`tools` ignored / unknown field)

- [ ] **Step 4: Implement**: `ChatRequest.tools`; in the `chat` endpoint, when `tools`:

```python
search_provider = search or make_search_provider(config.settings.web)
executor = ToolExecutor(search_provider, config.settings.web.max_results)
async def complete(payload: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=None) as client:
        resp = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload)
        return resp.json()
content, records = await run_tool_loop(complete, messages, executor)
```

skip the streaming branch, keep session persistence, return `{"content", "model", "usage": None, "sources", "rag_warning", "tool_calls": [...]}`.

- [ ] **Step 5: Run** `pytest tests/test_api.py -v` → all PASS (existing tests unchanged)

---

### Task 5: CLI `--web` + UI checkbox + client

**Files:**
- Modify: `src/xnch_llm/clients/rest.py`, `src/xnch_llm/cli/main.py`, `src/xnch_llm/ui/app.py`
- Test: `tests/test_cli.py`, `tests/test_ui.py`

**Interfaces:**
- Produces: `RestClient.chat(messages, model=None, use_rag=False, tools=False)`; `xnch-llm chat "..." --web`; Chat tab `gr.Checkbox("Web access")`.

- [ ] **Step 1: Failing CLI test**

```python
def test_chat_web_flag(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def chat(self, messages, model=None, use_rag=False, tools=False):
            seen["tools"] = tools
            return {"content": "ok"}

    monkeypatch.setattr("xnch_llm.cli.main.RestClient", FakeClient)
    result = runner.invoke(app, ["chat", "hi", "--web"])
    assert result.exit_code == 0
    assert seen["tools"] is True
```

- [ ] **Step 2: Run** → FAIL (unexpected keyword `tools` / no `--web`)

- [ ] **Step 3: Implement**: add `tools: bool = False` to `RestClient.chat` payload; `chat(message, model=None, stream=False, rag=False, web=False)` passes `tools=web`; UI `send_chat(message, history, web)` → `client.chat([...], tools=web)` and the checkbox is wired as an input.

- [ ] **Step 4: Run** `pytest tests/test_cli.py tests/test_ui.py -v` → all PASS

---

### Task 6: Docs

**Files:**
- Modify: `docs/GETTING_STARTED.md`, `docs/EXECUTIVE_SUMMARY.md`

- [ ] **Step 1**: GETTING_STARTED: add a "Web access (tool calling)" subsection: `xnch-llm chat "who won the 2026 f1 title?" --web`, UI checkbox, `"tools": true` REST example, `web:` settings block (provider `duckduckgo` | `searxng` | `tavily`), and a security note: fetched content is untrusted, `fetch_url` refuses private/loopback targets, results are truncated.
- [ ] **Step 2**: EXECUTIVE_SUMMARY: update the Integrations row and the test-count line.
- [ ] **Step 3**: No test; verify markdown renders (no command).

---

### Task 7: Final verification

- [ ] `.venv/bin/ruff check .` → All checks passed
- [ ] `.venv/bin/mypy src/` → Success, no issues
- [ ] `.venv/bin/pytest` → all pass (existing 83 + new)
- [ ] Live smoke (only if GPU free and a chat model can load): `xnch-llm chat "Search the web for the latest llama.cpp release and summarize" --web`, then `xnch-llm events` to confirm no errors. If the GPU is busy with foreign workloads, record the gate outputs and defer the live smoke.
