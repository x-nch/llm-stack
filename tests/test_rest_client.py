from typing import ClassVar

from xnch_llm.clients.rest import RestClient


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self._payload = payload or {}
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeHttp:
    instances: ClassVar[list["FakeHttp"]] = []

    def __init__(self, base_url, timeout=None):
        self.base_url = base_url
        self.calls = []
        FakeHttp.instances.append(self)

    def post(self, path, files=None, timeout=None, data=None, **kwargs):
        self.calls.append(("post", path, files))
        return FakeResponse({"text": "hi"})

    def get(self, path, params=None):
        self.calls.append(("get", path, params))
        return FakeResponse(content=b"wav-bytes")


def _client(monkeypatch) -> RestClient:
    FakeHttp.instances.clear()
    monkeypatch.setattr("xnch_llm.clients.rest.httpx.Client", FakeHttp)
    return RestClient("http://test")


def test_transcribe_accepts_str_path(monkeypatch, tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    client = _client(monkeypatch)
    assert client.transcribe(str(wav)) == {"text": "hi"}
    method, path, files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/audio/transcribe")
    assert files["file"][0] == "a.wav"


def test_fetch_downloads_artifact(monkeypatch):
    client = _client(monkeypatch)
    path = client.fetch("/audio/files/tts-1.wav")
    assert path.read_bytes() == b"wav-bytes"
    assert path.suffix == ".wav"
    assert FakeHttp.instances[0].calls == [("get", "/audio/files/tts-1.wav", None)]


def test_security_posts_query(monkeypatch):
    client = _client(monkeypatch)
    client.security("check this", code="x = 1", auto_load=True)
    method, path, _files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/security")


def test_webui_posts_prompt(monkeypatch):
    client = _client(monkeypatch)
    client.webui("a table", framework="react", component="table", auto_load=True)
    method, path, _files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/webui")


def test_media_video_posts_prompt(monkeypatch):
    client = _client(monkeypatch)
    client.media_video("a dog", steps=4, model="wan22-5b")
    method, path, _files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/media/video")


def test_edit_image_posts_multipart(monkeypatch, tmp_path):
    png = tmp_path / "in.png"
    png.write_bytes(b"PNG")
    client = _client(monkeypatch)
    client.edit_image(png, "make it night", steps=10, strength=0.6, seed=7)
    method, path, files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/media/edit")
    assert files["file"][0] == "in.png"


def test_animate_image_posts_multipart(monkeypatch, tmp_path):
    png = tmp_path / "in.png"
    png.write_bytes(b"PNG")
    client = _client(monkeypatch)
    client.animate_image(png, "waves", steps=4)
    method, path, _files = FakeHttp.instances[0].calls[0]
    assert (method, path) == ("post", "/media/animate")
