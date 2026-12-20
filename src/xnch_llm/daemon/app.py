import asyncio
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from ..config import AppConfig, ToolMode
from ..errors import ModelNotLoaded, XnchLlmError
from .audio_worker import StubAudioWorker
from .media_worker import StubMediaWorker
from .orchestrator import Orchestrator, StatusReport, reaper_loop
from .prompt_enhancer import ENHANCE_SYSTEM_PROMPT, parse_enhancement
from .rag import RagClient, assemble_rag_messages
from .state import StateStore
from .tool_calls import parse_tool_calls, render_tools_prompt
from .tools import ToolExecutor, run_tool_loop
from .web import WebSearchProvider, make_search_provider

_HTTP_STATUS = {
    "config_error": 400,
    "model_not_found": 404,
    "model_not_loaded": 409,
    "constraint_violation": 409,
    "vram_insufficient": 507,
    "port_in_use": 409,
    "model_load_failed": 500,
    "switch_failed": 500,
}


class Message(BaseModel):
    role: str
    content: str
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str | None = None
    ctx: int | None = None
    session_id: str | None = None
    stream: bool = False
    use_rag: bool = False
    rag_k: int | None = None
    server_tools: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None


class SecurityRequest(BaseModel):
    query: str
    code: str | None = None
    auto_load: bool = False


class WebuiRequest(BaseModel):
    prompt: str
    framework: str = "html"
    component: str = "page"
    auto_load: bool = False


class MediaRequest(BaseModel):
    prompt: str
    steps: int = Field(default=4, ge=1, le=50)
    model: str | None = None
    negative_prompt: str | None = None
    guidance_scale: float | None = Field(default=None, gt=0)
    seed: int | None = None
    width: int | None = Field(default=None, ge=64, le=2048)
    height: int | None = Field(default=None, ge=64, le=2048)


class PromptEnhanceRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int | None = None


class AudioRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = "af_heart"
    speed: float = Field(default=1.0, gt=0, le=3)


def _media_not_installed() -> HTTPException:
    return HTTPException(status_code=501, detail="media worker not installed")


def _audio_not_installed() -> HTTPException:
    return HTTPException(status_code=501, detail="audio worker not installed")


def _upstream_error(resp: httpx.Response) -> HTTPException:
    message = resp.text or f"HTTP {resp.status_code}"
    with suppress(ValueError, AttributeError):
        error = resp.json().get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or error)
        elif error:
            message = str(error)
    return HTTPException(
        status_code=resp.status_code if resp.status_code >= 400 else 502,
        detail=f"upstream model error: {message}",
    )


def _completion_data(resp: httpx.Response) -> dict[str, Any]:
    data: Any = None
    with suppress(ValueError):
        data = resp.json()
    if resp.status_code >= 400 or not isinstance(data, dict) or not data.get("choices"):
        raise _upstream_error(resp)
    return data


async def _chat_completion(port: int, payload: dict[str, Any]) -> httpx.Response:
    async with httpx.AsyncClient(timeout=None) as client:
        return await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload)


def _default_chat_model(running: set[str]) -> str:
    for preferred in ("ornith", "qwen3-14b", "coder-14b", "security", "uitars"):
        if preferred in running:
            return preferred
    raise ModelNotLoaded("no chat-capable model is loaded")


@asynccontextmanager
async def reaper_lifespan(orch: Orchestrator, interval_s: float) -> AsyncIterator[None]:
    await orch.ensure_fallback(require_no_stack=True)
    task = asyncio.create_task(reaper_loop(orch, interval_s))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_app(
    orchestrator: Orchestrator,
    config: AppConfig,
    state: StateStore,
    rag: RagClient | None = None,
    search: WebSearchProvider | None = None,
) -> FastAPI:
    lifespan = lambda _app: reaper_lifespan(  # FastAPI lifespan adapter
        orchestrator, config.settings.reaper_interval_s
    )
    app = FastAPI(title="xnch-llmd", lifespan=lifespan)
    security = HTTPBasic(auto_error=False)

    def check_auth(
        credentials: Annotated[HTTPBasicCredentials | None, Depends(security)] = None,
    ) -> None:
        auth = config.settings.auth
        if not auth.enabled:
            return
        if (
            credentials is None
            or credentials.username != auth.username
            or credentials.password != auth.password
        ):
            raise HTTPException(status_code=401, detail="invalid credentials")

    @app.exception_handler(XnchLlmError)
    async def _llm_error(_req: Request, exc: XnchLlmError) -> JSONResponse:
        return JSONResponse(
            status_code=_HTTP_STATUS.get(str(exc.code), 500),
            content={"error": str(exc), "code": str(exc.code)},
        )

    def _loaded_port(model: str) -> int:
        running = orchestrator.processes.running()
        if model not in running:
            raise ModelNotLoaded(
                f"model '{model}' is not loaded; activate a stack or load it first"
            )
        return running[model].port

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.get("/status", dependencies=[Depends(check_auth)])
    async def status() -> dict[str, Any]:
        report: StatusReport = await orchestrator.status()
        return {
            "active_stack": report.active_stack,
            "reserve_gb": report.reserve_gb,
            "vram": (
                {
                    "total_mb": report.vram.total_mb,
                    "used_mb": report.vram.used_mb,
                    "free_mb": report.vram.free_mb,
                }
                if report.vram
                else None
            ),
            "models": [
                {
                    "name": m.name,
                    "state": m.state,
                    "pid": m.pid,
                    "port": m.port,
                    "ctx": m.ctx,
                    "est_vram_mb": m.est_vram_mb,
                }
                for m in report.models
            ],
        }

    @app.get("/stacks", dependencies=[Depends(check_auth)])
    async def stacks() -> dict[str, Any]:
        return {
            "active": state.get_active_stack(),
            "stacks": [
                {
                    "id": s.id,
                    "name": s.name,
                    "users": s.users,
                    "models": [m.model_dump() for m in s.models],
                }
                for s in config.stacks.values()
            ],
        }

    @app.post("/stacks/{stack_id}/activate", dependencies=[Depends(check_auth)])
    async def activate(stack_id: int, force: bool = False) -> dict[str, Any]:
        await orchestrator.activate(stack_id, force=force)
        return {"active_stack": stack_id}

    @app.post("/stacks/deactivate", dependencies=[Depends(check_auth)])
    async def deactivate() -> dict[str, Any]:
        await orchestrator.deactivate()
        return {"active_stack": None}

    @app.post("/models/{name}/load", dependencies=[Depends(check_auth)])
    async def load_model(name: str, force: bool = False) -> dict[str, Any]:
        await orchestrator.load_model(name, force=force)
        return {"model": name, "state": "running"}

    @app.post("/models/{name}/unload", dependencies=[Depends(check_auth)])
    async def unload_model(name: str) -> dict[str, Any]:
        await orchestrator.unload_model(name)
        return {"model": name, "state": "stopped"}

    @app.get("/models", dependencies=[Depends(check_auth)])
    async def models() -> dict[str, Any]:
        return {
            name: {"kind": spec.kind, "port": spec.port, "max_ctx": spec.max_ctx}
            for name, spec in config.models.items()
        }

    @app.post("/chat", dependencies=[Depends(check_auth)], response_model=None)
    async def chat(req: ChatRequest) -> StreamingResponse | dict[str, Any]:
        model = req.model or _default_chat_model(set(orchestrator.processes.running()))
        mode = ToolMode.NONE
        if req.tools:
            spec = config.models.get(model)
            mode = spec.tools.mode if spec else ToolMode.NONE
            if mode == ToolMode.NONE:
                raise HTTPException(400, f"model {model!r} does not support tool calling")
            if req.stream:
                raise HTTPException(400, "streaming is not supported with tools")
        port = _loaded_port(model)
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        if req.tools and mode == ToolMode.EMULATED:
            messages = [
                {"role": "system", "content": render_tools_prompt(req.tools)},
                *messages,
            ]
        sources: list[dict[str, Any]] = []
        rag_warning: str | None = None
        if req.use_rag and rag is not None:
            query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            try:
                chunks = rag.search(query, k=req.rag_k or config.settings.rag.k)
                messages = assemble_rag_messages(messages, chunks)
                sources = [
                    {
                        "source": c.get("path") or c.get("source_path"),
                        "citation": c.get("citation"),
                        "score": c.get("score"),
                    }
                    for c in chunks
                ]
            except httpx.HTTPError as exc:
                rag_warning = f"rag service unavailable: {exc}"
        if req.server_tools:
            search_provider = search or make_search_provider(config.settings.web)
            executor = ToolExecutor(search_provider, config.settings.web.max_results)

            async def complete(tool_payload: dict[str, Any]) -> dict[str, Any]:
                async with httpx.AsyncClient(timeout=None) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{port}/v1/chat/completions", json=tool_payload
                    )
                    return _completion_data(resp)

            content, records = await run_tool_loop(complete, messages, executor)
            if req.session_id:
                state.add_message(req.session_id, "user", req.messages[-1].content)
                state.add_message(req.session_id, "assistant", content)
            return {
                "content": content,
                "model": model,
                "usage": None,
                "sources": sources,
                "rag_warning": rag_warning,
                "tool_calls": [
                    {"name": r.name, "arguments": r.arguments, "result": r.result}
                    for r in records
                ],
            }
        payload = {"messages": messages, "stream": req.stream}
        if req.tools and mode == ToolMode.NATIVE:
            payload["tools"] = req.tools
            if req.tool_choice is not None:
                payload["tool_choice"] = req.tool_choice
        if req.stream:

            async def gen() -> AsyncIterator[bytes]:
                async with (
                    httpx.AsyncClient(timeout=None) as client,
                    client.stream(
                        "POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload
                    ) as resp,
                ):
                    async for chunk in resp.aiter_bytes():
                        yield chunk

            return StreamingResponse(gen(), media_type="text/event-stream")
        resp = await _chat_completion(port, payload)
        data = _completion_data(resp)
        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content")
        if req.session_id:
            state.add_message(req.session_id, "user", req.messages[-1].content)
            state.add_message(req.session_id, "assistant", content or "")
        out = {
            "content": content,
            "model": model,
            "usage": data.get("usage"),
            "sources": sources,
            "rag_warning": rag_warning,
        }
        if req.tools:
            tool_call_error: str | None = None
            if mode == ToolMode.EMULATED:
                spec = config.models[model]
                content, tool_calls, skipped = parse_tool_calls(
                    content or "", spec.tools.protocol
                )
                if skipped:
                    label = "block" if skipped == 1 else "blocks"
                    tool_call_error = f"{skipped} malformed tool_call {label} left in content"
            else:
                tool_calls = message.get("tool_calls") or []
            out["content"] = content
            out["tool_calls"] = tool_calls
            out["finish_reason"] = "tool_calls" if tool_calls else choice.get("finish_reason")
            if tool_call_error:
                out["tool_call_error"] = tool_call_error
        return out

    @app.post("/security", dependencies=[Depends(check_auth)])
    async def security_query(req: SecurityRequest) -> dict[str, Any]:
        if req.auto_load:
            await orchestrator.load_model("security")
        port = _loaded_port("security")
        text = req.query + (f"\n\n```\n{req.code}\n```" if req.code else "")
        resp = await _chat_completion(
            port, {"messages": [{"role": "user", "content": text}], "stream": False}
        )
        return {
            "content": _completion_data(resp)["choices"][0]["message"]["content"],
            "model": "security",
        }

    @app.post("/webui", dependencies=[Depends(check_auth)])
    async def webui(req: WebuiRequest) -> dict[str, Any]:
        if req.auto_load:
            await orchestrator.load_model("coder-14b")
        port = _loaded_port("coder-14b")
        text = f"Generate a {req.component} using {req.framework}. {req.prompt}"
        resp = await _chat_completion(
            port, {"messages": [{"role": "user", "content": text}], "stream": False}
        )
        return {
            "code": _completion_data(resp)["choices"][0]["message"]["content"],
            "language": req.framework,
            "model": "coder-14b",
        }

    def _artifact(kind: str, filename: str) -> FileResponse:
        base = Path(config.settings.data_dir).expanduser() / kind
        path = (base / filename).resolve()
        if base.resolve() not in path.parents:
            raise HTTPException(400, "invalid filename")
        if not path.is_file():
            raise HTTPException(404, "artifact not found")
        return FileResponse(path)

    @app.get("/media/files/{filename}", dependencies=[Depends(check_auth)])
    async def media_file(filename: str) -> FileResponse:
        return _artifact("media", filename)

    @app.get("/audio/files/{filename}", dependencies=[Depends(check_auth)])
    async def audio_file(filename: str) -> FileResponse:
        return _artifact("audio", filename)

    @app.post("/media/image", dependencies=[Depends(check_auth)])
    async def media_image(req: MediaRequest) -> dict[str, Any]:
        if isinstance(orchestrator.media, StubMediaWorker):
            raise _media_not_installed()
        model = req.model or "flux-schnell"
        params = req.model_dump(exclude={"prompt", "steps", "model"}, exclude_none=True)
        await orchestrator.load_model(model)
        path = await orchestrator.media.generate_image(req.prompt, req.steps, **params)
        return {
            "path": str(path),
            "url": f"/media/files/{Path(path).name}",
            "model": model,
        }

    @app.post("/media/video", dependencies=[Depends(check_auth)])
    async def media_video(req: MediaRequest) -> dict[str, Any]:
        if isinstance(orchestrator.media, StubMediaWorker):
            raise _media_not_installed()
        model = req.model or "wan21-14b"
        params = req.model_dump(exclude={"prompt", "steps", "model"}, exclude_none=True)
        await orchestrator.load_model(model)
        path = await orchestrator.media.generate_video(req.prompt, req.steps, **params)
        return {
            "path": str(path),
            "url": f"/media/files/{Path(path).name}",
            "model": model,
        }

    @app.post("/media/prompt", dependencies=[Depends(check_auth)])
    async def media_prompt(req: PromptEnhanceRequest) -> dict[str, Any]:
        await orchestrator.load_model("prompt-enhancer")
        port = _loaded_port("prompt-enhancer")
        resp = await _chat_completion(
            port,
            {
                "messages": [
                    {"role": "system", "content": ENHANCE_SYSTEM_PROMPT},
                    {"role": "user", "content": req.prompt},
                ],
                "stream": False,
                "temperature": 0.3,
                "max_tokens": 256,
            },
        )
        text = _completion_data(resp)["choices"][0]["message"]["content"]
        parsed = parse_enhancement(text, req.prompt)
        seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
        return {"positive": parsed["positive"], "negative": parsed["negative"], "seed": seed}

    @app.post("/audio/synthesize", dependencies=[Depends(check_auth)])
    async def audio_synthesize(req: AudioRequest) -> dict[str, Any]:
        if isinstance(orchestrator.audio, StubAudioWorker):
            raise _audio_not_installed()
        kannada = req.voice.lower() in ("kn", "kan", "kannada")
        model_name = "mms-tts-kan" if kannada else "kokoro"
        await orchestrator.load_model(model_name)
        path = await orchestrator.audio.synthesize(req.text, req.voice, req.speed)
        return {
            "path": str(path),
            "url": f"/audio/files/{Path(path).name}",
            "model": model_name,
            "voice": req.voice,
        }

    @app.post("/audio/transcribe", dependencies=[Depends(check_auth)])
    async def audio_transcribe(
        file: Annotated[UploadFile, File()],
        language: Annotated[str | None, Form()] = None,
        model: Annotated[str, Form()] = "whisper-large-v3",
    ) -> dict[str, Any]:
        if isinstance(orchestrator.audio, StubAudioWorker):
            raise _audio_not_installed()
        await orchestrator.load_model(model)
        text = await orchestrator.audio.transcribe(await file.read(), language=language or None)
        print(f"transcribe model={model} language={language or 'auto'} chars={len(text)}", flush=True)
        return {"text": text, "model": model}

    def _validate_image(data: bytes) -> None:
        import io

        from PIL import Image, UnidentifiedImageError

        try:
            Image.open(io.BytesIO(data)).verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(400, "invalid image file") from exc

    @app.post("/media/edit", dependencies=[Depends(check_auth)])
    async def media_edit(
        file: Annotated[UploadFile, File()],
        prompt: Annotated[str, Form(min_length=1)],
        steps: Annotated[int, Form(ge=1, le=50)] = 20,
        strength: Annotated[float, Form(gt=0, le=1)] = 0.6,
        model: Annotated[str | None, Form()] = None,
        negative_prompt: Annotated[str | None, Form()] = None,
        seed: Annotated[int | None, Form()] = None,
    ) -> dict[str, Any]:
        if isinstance(orchestrator.media, StubMediaWorker):
            raise _media_not_installed()
        data = await file.read()
        _validate_image(data)
        target = model or "qwen-image-uncensored"
        params: dict[str, Any] = {}
        if negative_prompt:
            params["negative_prompt"] = negative_prompt
        if seed is not None:
            params["seed"] = seed
        await orchestrator.load_model(target)
        path = await orchestrator.media.edit_image(data, prompt, steps, strength, **params)
        return {"path": str(path), "url": f"/media/files/{Path(path).name}", "model": target}

    @app.post("/media/animate", dependencies=[Depends(check_auth)])
    async def media_animate(
        file: Annotated[UploadFile, File()],
        prompt: Annotated[str, Form(min_length=1)],
        steps: Annotated[int, Form(ge=1, le=50)] = 8,
        model: Annotated[str | None, Form()] = None,
        seed: Annotated[int | None, Form()] = None,
    ) -> dict[str, Any]:
        if isinstance(orchestrator.media, StubMediaWorker):
            raise _media_not_installed()
        data = await file.read()
        _validate_image(data)
        target = model or "wan22-5b"
        params: dict[str, Any] = {}
        if seed is not None:
            params["seed"] = seed
        await orchestrator.load_model(target)
        path = await orchestrator.media.animate_image(data, prompt, steps, **params)
        return {"path": str(path), "url": f"/media/files/{Path(path).name}", "model": target}

    @app.get("/sessions/{session_id}", dependencies=[Depends(check_auth)])
    async def get_session(session_id: str) -> dict[str, Any]:
        session = state.get_session(session_id)
        if session is None:
            raise HTTPException(404, "session not found")
        return {
            "id": session.id,
            "title": session.title,
            "messages": [{"role": m.role, "content": m.content} for m in session.messages],
        }

    @app.get("/events", dependencies=[Depends(check_auth)])
    async def events(since: int = 0, limit: int = 100) -> dict[str, Any]:
        return {
            "events": [
                {"id": e.id, "ts": e.ts, "kind": e.kind, "model": e.model, "detail": e.detail}
                for e in state.events(since=since, limit=limit)
            ]
        }

    return app
