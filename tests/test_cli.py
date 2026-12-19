from typer.testing import CliRunner

from xnch_llm.cli.main import app

runner = CliRunner()


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ["serve", "ui", "stack", "model", "vram", "chat", "events"]:
        assert cmd in result.output


def test_stack_status_hits_daemon(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, base_url):
            calls["url"] = base_url

        def status(self):
            return {"active_stack": 2, "models": []}

    monkeypatch.setenv("XNCH_LLM_URL", "http://example:9999")
    monkeypatch.setattr("xnch_llm.cli.main.RestClient", FakeClient)
    result = runner.invoke(app, ["stack", "status"])
    assert result.exit_code == 0
    assert calls["url"] == "http://example:9999"
    assert "2" in result.output


def test_speak_hits_daemon(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def synthesize(self, text, voice="af_heart", speed=1.0):
            calls["tts"] = (text, voice, speed)
            return {"path": "/tmp/x.wav"}

    monkeypatch.setattr("xnch_llm.cli.main.RestClient", FakeClient)
    result = runner.invoke(app, ["speak", "hello", "--voice", "af_bella"])
    assert result.exit_code == 0
    assert calls["tts"] == ("hello", "af_bella", 1.0)
    assert "/tmp/x.wav" in result.output


def test_transcribe_hits_daemon(monkeypatch, tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    calls = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def transcribe(self, path):
            calls["path"] = path
            return {"text": "hi"}

    monkeypatch.setattr("xnch_llm.cli.main.RestClient", FakeClient)
    result = runner.invoke(app, ["transcribe", str(wav)])
    assert result.exit_code == 0
    assert calls["path"] == wav
    assert "hi" in result.output


def test_chat_web_flag(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def chat(self, messages, model=None, use_rag=False, server_tools=False):
            seen["server_tools"] = server_tools
            return {"content": "ok"}

    monkeypatch.setattr("xnch_llm.cli.main.RestClient", FakeClient)
    result = runner.invoke(app, ["chat", "hi", "--web"])
    assert result.exit_code == 0
    assert seen["server_tools"] is True
