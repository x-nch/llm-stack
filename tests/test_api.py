import httpx
import pytest

from test_orchestrator import _config, _orchestrator
from xnch_llm.config import ToolMode, ToolSpec
from xnch_llm.daemon.app import create_app


@pytest.fixture
async def make_client(tmp_path):
    orchs = []
    clients = []

    def factory(media=None, rag=None, audio=None, search=None, tools=None):
        config = _config(tmp_path)
        for name, spec in (tools or {}).items():
            config.models[name].tools = spec
        orch = _orchestrator(config, tmp_path, media=media, audio=audio)
        transport = httpx.ASGITransport(
            app=create_app(orch, config, orch.state, rag=rag, search=search)
        )
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        orchs.append(orch)
        clients.append(client)
        return client

    yield factory
    for c in clients:
        await c.aclose()
    for o in orchs:
        await o.deactivate()


@pytest.fixture
async def client(make_client):
    return make_client()


async def test_health(client):
    resp = await client.get("/health")
    assert resp.json() == {"status": "ok"}


async def test_stacks_listing(client):
    data = (await client.get("/stacks")).json()
    assert {s["id"] for s in data["stacks"]} == {1, 2, 3, 4}


async def test_activate_and_status(client):
    assert (await client.post("/stacks/1/activate")).status_code == 200
    status = (await client.get("/status")).json()
    assert status["active_stack"] == 1
    ornith = next(m for m in status["models"] if m["name"] == "ornith")
    assert ornith["state"] == "running"


async def test_activate_unknown_stack_404(client):
    assert (await client.post("/stacks/99/activate")).status_code == 404


async def test_chat_proxies_to_loaded_model(client):
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "ornith", "stream": False},
    )
    assert resp.status_code == 200
    assert resp.json()["content"] == "hello from fake"


async def test_chat_streaming(client):
    await client.post("/stacks/1/activate")
    async with client.stream(
        "POST",
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "ornith", "stream": True},
    ) as resp:
        body = (await resp.aread()).decode()
    assert resp.status_code == 200
    assert "hello" in body
    assert "[DONE]" in body


async def test_chat_surfaces_upstream_error(client):
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "assistant", "content": "again"},
            ],
            "model": "ornith",
            "stream": False,
        },
    )
    assert resp.status_code == 400
    assert "2 or more assistant messages" in resp.json()["detail"]


async def test_chat_unloaded_model_409(client):
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "ornith", "stream": False},
    )
    assert resp.status_code == 409


async def test_webui_requires_coder_model(client):
    resp = await client.post("/webui", json={"prompt": "make a table"})
    assert resp.status_code == 409


async def test_media_stub_501(client):
    assert (await client.post("/media/image", json={"prompt": "x"})).status_code == 501
    assert (await client.post("/media/video", json={"prompt": "x"})).status_code == 501


async def test_events_listing(client):
    await client.post("/stacks/1/activate")
    data = (await client.get("/events")).json()
    kinds = [e["kind"] for e in data["events"]]
    assert "stack_activated" in kinds


async def test_sessions_missing_404(client):
    resp = await client.get("/sessions/missing")
    assert resp.status_code == 404


async def test_media_image_with_worker(make_client, tmp_path):
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    fake = FakeMediaWorker(image_path=tmp_path / "img.png")
    client = make_client(media=fake)
    resp = await client.post("/media/image", json={"prompt": "a cat", "steps": 4})
    assert resp.status_code == 200
    assert resp.json()["path"] == str(tmp_path / "img.png")
    assert ("load", "flux-schnell") in fake.calls
    assert any(c[:2] == ("image", "a cat") for c in fake.calls)


async def test_media_image_forwards_params(make_client, tmp_path):
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    fake = FakeMediaWorker(image_path=tmp_path / "img.png")
    client = make_client(media=fake)
    resp = await client.post(
        "/media/image",
        json={
            "prompt": "a cat",
            "steps": 4,
            "negative_prompt": "blurry",
            "guidance_scale": 4.5,
            "seed": 7,
            "width": 768,
            "height": 512,
        },
    )
    assert resp.status_code == 200
    image_call = next(c for c in fake.calls if c[0] == "image")
    assert image_call[2] == {
        "negative_prompt": "blurry",
        "guidance_scale": 4.5,
        "seed": 7,
        "width": 768,
        "height": 512,
    }


async def test_media_video_blocked_by_mutex(make_client):
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    client = make_client(media=FakeMediaWorker())
    await client.post("/stacks/2/activate")  # qwen3 resident
    resp = await client.post("/media/video", json={"prompt": "a dog"})
    assert resp.status_code == 409


async def test_audio_synthesize_with_worker(make_client, tmp_path):
    from xnch_llm.daemon.audio_worker import FakeAudioWorker

    fake = FakeAudioWorker(wav_path=tmp_path / "out.wav")
    client = make_client(audio=fake)
    resp = await client.post("/audio/synthesize", json={"text": "hello"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["path"] == str(tmp_path / "out.wav")
    assert body["url"] == "/audio/files/out.wav"
    assert body["model"] == "kokoro"
    assert ("load", "kokoro") in fake.calls
    assert ("tts", "hello") in fake.calls


async def test_audio_transcribe_with_worker(make_client):
    from xnch_llm.daemon.audio_worker import FakeAudioWorker

    fake = FakeAudioWorker(transcript="hi there")
    client = make_client(audio=fake)
    resp = await client.post(
        "/audio/transcribe", files={"file": ("a.wav", b"RIFF", "audio/wav")}
    )
    assert resp.status_code == 200
    assert resp.json() == {"text": "hi there", "model": "whisper-large-v3"}


async def test_audio_stub_501(client):
    assert (await client.post("/audio/synthesize", json={"text": "x"})).status_code == 501
    resp = await client.post("/audio/transcribe", files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert resp.status_code == 501


async def test_chat_with_tools_runs_loop(make_client):
    from xnch_llm.daemon.web import SearchResult

    class FakeSearch:
        async def search(self, query, k):
            return [SearchResult(title="T1", url="https://a.example", snippet="S1")]

    client = make_client(search=FakeSearch())
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "ornith", "server_tools": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == "hello from fake"
    assert data["tool_calls"][0]["name"] == "web_search"
    assert "T1" in data["tool_calls"][0]["result"]


async def test_chat_with_rag_returns_sources(make_client):
    from xnch_llm.daemon.rag import FakeRagClient

    rag = FakeRagClient(
        results=[
            {"source_path": "/docs/a.md", "content": "alpha", "score": 0.9},
            {"source_path": "/docs/b.md", "content": "beta", "score": 0.8},
        ]
    )
    client = make_client(rag=rag)
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "what is alpha?"}], "use_rag": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert [s["source"] for s in body["sources"]] == ["/docs/a.md", "/docs/b.md"]
    assert rag.queries == ["what is alpha?"]


async def test_chat_with_rag_down_warns_but_answers(make_client):
    from xnch_llm.daemon.rag import FakeRagClient

    rag = FakeRagClient(error=httpx.ConnectError("connection refused"))
    client = make_client(rag=rag)
    await client.post("/stacks/1/activate")
    resp = await client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "use_rag": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["content"] == "hello from fake"
    assert "rag service unavailable" in body["rag_warning"]


async def test_audio_artifact_served(client, tmp_path):
    audio_dir = tmp_path / "data" / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "tts-1.wav").write_bytes(b"RIFFfake")
    resp = await client.get("/audio/files/tts-1.wav")
    assert resp.status_code == 200
    assert resp.content == b"RIFFfake"


async def test_artifact_rejects_traversal(client):
    resp = await client.get("/audio/files/..%2Fstate.db")
    assert resp.status_code in (400, 404)
    assert b"CREATE TABLE" not in resp.content


async def test_artifact_missing_404(client):
    resp = await client.get("/media/files/nope.png")
    assert resp.status_code == 404


async def test_reaper_lifespan_starts_and_stops():
    import asyncio

    from xnch_llm.daemon.app import reaper_lifespan

    calls = 0

    class FakeOrch:
        async def reap_idle(self):
            nonlocal calls
            calls += 1
            return []

        async def ensure_fallback(self, require_no_stack: bool = False):
            pass

    async with reaper_lifespan(FakeOrch(), 0.01):
        await asyncio.sleep(0.03)
    observed = calls
    assert observed >= 1
    await asyncio.sleep(0.03)
    assert calls == observed


async def test_reaper_lifespan_loads_fallback_on_startup(tmp_path):
    from xnch_llm.daemon.app import reaper_lifespan

    config = _config(tmp_path)
    orch = _orchestrator(config, tmp_path)
    async with reaper_lifespan(orch, 60):
        assert "ornith" in orch.processes.running()
    await orch.deactivate()


async def test_reaper_lifespan_skips_fallback_when_running(tmp_path):
    from xnch_llm.daemon.app import reaper_lifespan

    config = _config(tmp_path)
    orch = _orchestrator(config, tmp_path)
    await orch.load_model("qwen3")
    async with reaper_lifespan(orch, 60):
        assert "ornith" not in orch.processes.running()
        assert "qwen3" in orch.processes.running()
    await orch.deactivate()


async def test_media_prompt_falls_back_when_model_output_not_json(client):
    resp = await client.post("/media/prompt", json={"prompt": "a cat"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["positive"] == "a cat"
    assert body["negative"] == ""
    assert isinstance(body["seed"], int)


async def test_media_edit_with_worker(make_client, tmp_path):
    from test_media_worker import _png_bytes
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    fake = FakeMediaWorker(image_path=tmp_path / "edit.png")
    client = make_client(media=fake)
    resp = await client.post(
        "/media/edit",
        files={"file": ("in.png", _png_bytes(), "image/png")},
        data={"prompt": "make it night", "strength": "0.6", "seed": "7"},
    )
    assert resp.status_code == 200
    assert resp.json()["url"] == "/media/files/edit.png"
    edit_call = next(c for c in fake.calls if c[0] == "edit")
    assert edit_call[1] == "make it night"
    assert edit_call[2] == {"strength": 0.6, "seed": 7}


async def test_media_animate_with_worker(make_client, tmp_path):
    from test_media_worker import _png_bytes
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    fake = FakeMediaWorker(video_path=tmp_path / "anim.mp4")
    client = make_client(media=fake)
    resp = await client.post(
        "/media/animate",
        files={"file": ("in.png", _png_bytes(), "image/png")},
        data={"prompt": "waves"},
    )
    assert resp.status_code == 200
    assert resp.json()["url"] == "/media/files/anim.mp4"
    assert any(c[0] == "animate" and c[1] == "waves" for c in fake.calls)


async def test_media_edit_stub_501(client):
    from test_media_worker import _png_bytes

    resp = await client.post(
        "/media/edit",
        files={"file": ("in.png", _png_bytes(), "image/png")},
        data={"prompt": "x"},
    )
    assert resp.status_code == 501


async def test_media_edit_bad_image_400(make_client):
    from xnch_llm.daemon.media_worker import FakeMediaWorker

    client = make_client(media=FakeMediaWorker())
    resp = await client.post(
        "/media/edit",
        files={"file": ("in.png", b"not an image", "image/png")},
        data={"prompt": "x"},
    )
    assert resp.status_code == 400


async def test_tools_rejected_when_model_has_no_tool_support(client):
    resp = await client.post(
        "/chat",
        json={
            "model": "prompt-enhancer",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "x", "parameters": {}}}],
        },
    )
    assert resp.status_code == 400
    assert "does not support tool calling" in resp.json()["detail"]


class _FakeCompletion:
    status_code = 200
    text = ""

    def __init__(self, message: dict, finish_reason: str = "tool_calls"):
        self._message = message
        self._finish_reason = finish_reason

    def json(self):
        return {"choices": [{"message": self._message, "finish_reason": self._finish_reason}]}


async def test_native_tools_passthrough(make_client, monkeypatch):
    client = make_client(tools={"ornith": ToolSpec(mode=ToolMode.NATIVE, jinja=True)})
    await client.post("/stacks/1/activate")
    captured = {}

    async def fake(port, payload):
        captured.update(payload)
        return _FakeCompletion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{\"query\": \"x\"}"},
                    }
                ],
            }
        )

    monkeypatch.setattr("xnch_llm.daemon.app._chat_completion", fake)
    resp = await client.post(
        "/chat",
        json={
            "model": "ornith",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
            "tool_choice": "auto",
        },
    )
    body = resp.json()
    assert captured["tools"][0]["function"]["name"] == "web_search"
    assert captured["tool_choice"] == "auto"
    assert body["tool_calls"][0]["function"]["name"] == "web_search"
    assert body["finish_reason"] == "tool_calls"


async def test_emulated_tools_roundtrip(make_client, monkeypatch):
    client = make_client(tools={"security": ToolSpec(mode=ToolMode.EMULATED)})
    await client.post("/stacks/1/activate")
    await client.post("/models/security/load")
    captured = {}

    async def fake(port, payload):
        captured.update(payload)
        return _FakeCompletion(
            {
                "role": "assistant",
                "content": '<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>',
            },
            finish_reason="stop",
        )

    monkeypatch.setattr("xnch_llm.daemon.app._chat_completion", fake)
    resp = await client.post(
        "/chat",
        json={
            "model": "security",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
            "tool_choice": "auto",
        },
    )
    body = resp.json()
    assert captured["messages"][0]["role"] == "system"
    assert "web_search" in captured["messages"][0]["content"]
    assert "tools" not in captured  # schemas go in the prompt, not the payload
    assert "tool_choice" not in captured
    assert body["content"] == ""
    assert body["tool_calls"][0]["function"]["name"] == "web_search"
    assert body["finish_reason"] == "tool_calls"


async def test_emulated_malformed_call_reports_error(make_client, monkeypatch):
    client = make_client(tools={"security": ToolSpec(mode=ToolMode.EMULATED)})
    await client.post("/stacks/1/activate")
    await client.post("/models/security/load")

    async def fake(port, payload):
        return _FakeCompletion(
            {"role": "assistant", "content": "<tool_call>not json</tool_call>"},
            finish_reason="stop",
        )

    monkeypatch.setattr("xnch_llm.daemon.app._chat_completion", fake)
    resp = await client.post(
        "/chat",
        json={
            "model": "security",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
        },
    )
    body = resp.json()
    assert body["content"] == "<tool_call>not json</tool_call>"
    assert body["tool_calls"] == []
    assert body["tool_call_error"] == "1 malformed tool_call block left in content"


async def test_tool_message_roundtrip(make_client, monkeypatch):
    client = make_client()
    await client.post("/stacks/1/activate")
    captured = {}

    async def fake(port, payload):
        captured.update(payload)
        return _FakeCompletion({"role": "assistant", "content": "done"})

    monkeypatch.setattr("xnch_llm.daemon.app._chat_completion", fake)
    resp = await client.post(
        "/chat",
        json={
            "model": "ornith",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            ],
        },
    )
    assert resp.status_code == 200
    messages = captured["messages"]
    assert "tool_call_id" not in messages[0]
    assert messages[1]["tool_calls"][0]["id"] == "call_1"
    assert messages[2] == {"role": "tool", "content": "result", "tool_call_id": "call_1"}
