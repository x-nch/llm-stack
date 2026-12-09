import os
import tempfile
from pathlib import Path
from typing import Any, cast

import httpx


class RestClient:
    def __init__(self, base_url: str, timeout: float | None = 30.0) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=timeout)

    @property
    def base_url(self) -> str:
        return str(self._http.base_url)

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        resp = self._http.get(path, params=params)
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def _post(self, path: str, **params: Any) -> dict[str, Any]:
        resp = self._http.post(path, params=params)
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def status(self) -> dict[str, Any]:
        return self._get("/status")

    def stacks(self) -> dict[str, Any]:
        return self._get("/stacks")

    def activate(self, stack_id: int, force: bool = False) -> dict[str, Any]:
        return self._post(f"/stacks/{stack_id}/activate", force=force)

    def deactivate(self) -> dict[str, Any]:
        return self._post("/stacks/deactivate")

    def load(self, name: str) -> dict[str, Any]:
        return self._post(f"/models/{name}/load")

    def unload(self, name: str) -> dict[str, Any]:
        return self._post(f"/models/{name}/unload")

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        use_rag: bool = False,
    ) -> dict[str, Any]:
        resp = self._http.post(
            "/chat",
            json={"messages": messages, "model": model, "stream": False, "use_rag": use_rag},
        )
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def post_json(
        self, path: str, payload: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        resp = self._http.post(path, json=payload, timeout=timeout)
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def events(self, since: int = 0) -> dict[str, Any]:
        return self._get("/events", since=since)

    def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> dict[str, Any]:
        return self.post_json(
            "/audio/synthesize", {"text": text, "voice": voice, "speed": speed}, timeout=None
        )

    def transcribe(self, path: str | Path) -> dict[str, Any]:
        file_path = Path(path)
        with file_path.open("rb") as fh:
            resp = self._http.post(
                "/audio/transcribe", files={"file": (file_path.name, fh)}, timeout=None
            )
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def fetch(self, url_path: str) -> Path:
        resp = self._http.get(url_path)
        resp.raise_for_status()
        fd, name = tempfile.mkstemp(suffix=Path(url_path).suffix)
        os.close(fd)
        path = Path(name)
        path.write_bytes(resp.content)
        return path

    def media_image(self, prompt: str, steps: int = 4, model: str | None = None) -> dict[str, Any]:
        return self.post_json(
            "/media/image", {"prompt": prompt, "steps": steps, "model": model}, timeout=None
        )
