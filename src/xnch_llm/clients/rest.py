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
        server_tools: bool = False,
    ) -> dict[str, Any]:
        resp = self._http.post(
            "/chat",
            json={
                "messages": messages,
                "model": model,
                "stream": False,
                "use_rag": use_rag,
                "server_tools": server_tools,
            },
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

    def security(
        self, query: str, code: str | None = None, auto_load: bool = False
    ) -> dict[str, Any]:
        return self.post_json(
            "/security", {"query": query, "code": code, "auto_load": auto_load}, timeout=None
        )

    def webui(
        self,
        prompt: str,
        framework: str = "html",
        component: str = "page",
        auto_load: bool = False,
    ) -> dict[str, Any]:
        return self.post_json(
            "/webui",
            {
                "prompt": prompt,
                "framework": framework,
                "component": component,
                "auto_load": auto_load,
            },
            timeout=None,
        )

    def media_image(
        self, prompt: str, steps: int = 4, model: str | None = None, **params: Any
    ) -> dict[str, Any]:
        return self.post_json(
            "/media/image",
            {"prompt": prompt, "steps": steps, "model": model, **params},
            timeout=None,
        )

    def media_video(
        self, prompt: str, steps: int = 4, model: str | None = None, **params: Any
    ) -> dict[str, Any]:
        return self.post_json(
            "/media/video",
            {"prompt": prompt, "steps": steps, "model": model, **params},
            timeout=None,
        )

    def _post_image(self, endpoint: str, path: str | Path, data: dict[str, Any]) -> dict[str, Any]:
        file_path = Path(path)
        form = {key: str(value) for key, value in data.items() if value is not None}
        with file_path.open("rb") as fh:
            resp = self._http.post(
                endpoint,
                files={"file": (file_path.name, fh, "image/png")},
                data=form,
                timeout=None,
            )
        resp.raise_for_status()
        return cast(dict[str, Any], resp.json())

    def edit_image(
        self,
        path: str | Path,
        prompt: str,
        steps: int = 20,
        strength: float = 0.6,
        model: str | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        data = {"prompt": prompt, "steps": steps, "strength": strength, "model": model}
        data.update({key: value for key, value in params.items() if value is not None})
        return self._post_image("/media/edit", path, data)

    def animate_image(
        self,
        path: str | Path,
        prompt: str,
        steps: int = 8,
        model: str | None = None,
        **params: Any,
    ) -> dict[str, Any]:
        data = {"prompt": prompt, "steps": steps, "model": model}
        data.update({key: value for key, value in params.items() if value is not None})
        return self._post_image("/media/animate", path, data)

    def models(self) -> dict[str, Any]:
        return self._get("/models")

    def enhance_prompt(self, prompt: str, seed: int | None = None) -> dict[str, Any]:
        return self.post_json("/media/prompt", {"prompt": prompt, "seed": seed}, timeout=None)
