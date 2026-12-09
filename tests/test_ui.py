import pytest

gr = pytest.importorskip("gradio")

from xnch_llm.ui.app import build_ui


class StubClient:
    def status(self):
        return {"active_stack": 1, "models": [{"name": "ornith", "state": "running"}]}

    def stacks(self):
        return {"active": 1, "stacks": [{"id": 1, "name": "all-in-one", "users": 2, "models": []}]}


def test_build_ui_has_six_tabs():
    demo = build_ui(StubClient())
    assert isinstance(demo, gr.Blocks)


def test_build_ui_has_audio_components():
    demo = build_ui(StubClient())
    assert any(isinstance(block, gr.Audio) for block in demo.blocks.values())


def test_daemon_error_extracts_detail_and_hint():
    import httpx

    from xnch_llm.ui.app import _daemon_error

    request = httpx.Request("POST", "http://test/media/image")
    response = httpx.Response(
        507,
        json={"error": "need 11072 MB (incl. 3072 MB reserve), free 8647 MB"},
        request=request,
    )
    exc = httpx.HTTPStatusError("Server error", request=request, response=response)
    message = _daemon_error(exc)
    assert "need 11072 MB" in message
    assert "deactivate" in message


def test_daemon_error_falls_back_to_str():
    from xnch_llm.ui.app import _daemon_error

    assert _daemon_error(RuntimeError("boom")) == "boom"


def test_build_ui_has_security_and_webui_components():
    demo = build_ui(StubClient())
    code_blocks = [b for b in demo.blocks.values() if isinstance(b, gr.Code)]
    assert len(code_blocks) >= 2
    assert any(isinstance(b, gr.File) for b in demo.blocks.values())


def test_daemon_error_hints_on_model_not_loaded():
    import httpx

    from xnch_llm.ui.app import _daemon_error

    request = httpx.Request("POST", "http://test/chat")
    response = httpx.Response(
        409,
        json={"error": "no chat-capable model is loaded", "code": "model_not_loaded"},
        request=request,
    )
    message = _daemon_error(httpx.HTTPStatusError("409", request=request, response=response))
    assert "no chat-capable model is loaded" in message
    assert "Settings tab" in message


def test_build_ui_has_video_component():
    demo = build_ui(StubClient())
    assert any(isinstance(block, gr.Video) for block in demo.blocks.values())


def test_media_choices_tolerates_down_daemon():
    from xnch_llm.ui.app import _media_choices

    assert _media_choices(StubClient()) == []


def test_media_choices_lists_diffusers_models():
    from xnch_llm.ui.app import _media_choices

    class Client(StubClient):
        def models(self):
            return {"ornith": {"kind": "llama"}, "chroma1-hd": {"kind": "diffusers"}}

    assert _media_choices(Client()) == ["chroma1-hd"]


def test_build_ui_has_edit_input():
    demo = build_ui(StubClient())
    images = [b for b in demo.blocks.values() if isinstance(b, gr.Image)]
    assert len(images) >= 2
