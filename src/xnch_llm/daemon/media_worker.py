import asyncio
import gc
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

from ..config import ModelSpec
from ..errors import ConstraintViolation


class MediaWorker(Protocol):
    def loaded(self) -> set[str]: ...

    async def load(self, name: str, spec: ModelSpec) -> None: ...

    async def unload(self, name: str) -> None: ...

    async def generate_image(self, prompt: str, steps: int, **params: Any) -> Path: ...

    async def generate_video(self, prompt: str, steps: int, **params: Any) -> Path: ...

    async def edit_image(
        self, image: bytes, prompt: str, steps: int, strength: float, **params: Any
    ) -> Path: ...

    async def animate_image(self, image: bytes, prompt: str, steps: int, **params: Any) -> Path: ...


class StubMediaWorker:
    """Placeholder worker: media generation is not installed."""

    def loaded(self) -> set[str]:
        return set()

    async def load(self, name: str, spec: ModelSpec) -> None:
        raise NotImplementedError("media worker not installed")

    async def unload(self, name: str) -> None:
        return None

    async def generate_image(self, prompt: str, steps: int, **params: Any) -> Path:
        raise NotImplementedError("media worker not installed")

    async def generate_video(self, prompt: str, steps: int, **params: Any) -> Path:
        raise NotImplementedError("media worker not installed")

    async def edit_image(
        self, image: bytes, prompt: str, steps: int, strength: float, **params: Any
    ) -> Path:
        raise NotImplementedError("media worker not installed")

    async def animate_image(self, image: bytes, prompt: str, steps: int, **params: Any) -> Path:
        raise NotImplementedError("media worker not installed")


def edit_pipeline_class(name: str) -> type[Any]:
    if name.startswith("qwen"):
        from diffusers import QwenImageImg2ImgPipeline

        return QwenImageImg2ImgPipeline
    if name.startswith("flux"):
        from diffusers import FluxImg2ImgPipeline

        return FluxImg2ImgPipeline
    raise ConstraintViolation(f"model '{name}' does not support image editing")


def animate_pipeline_class(name: str) -> type[Any]:
    if name.startswith("wan"):
        from diffusers import WanImageToVideoPipeline

        return WanImageToVideoPipeline
    raise ConstraintViolation(f"model '{name}' does not support image-to-video")


def _open_image(data: bytes) -> Any:
    import io

    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


def _default_pipeline_factory(spec: ModelSpec) -> Any:
    """Load a diffusers pipeline with NF4 quantization (runs on the 3090 only)."""
    import torch
    from diffusers import DiffusionPipeline
    from diffusers.quantizers import PipelineQuantizationConfig  # type: ignore[attr-defined]

    if spec.base_hf_id:
        from diffusers import QwenImage21Transformer2DModel

        transformer = QwenImage21Transformer2DModel.from_pretrained(  # type: ignore[no-untyped-call]
            spec.hf_id,
            subfolder=spec.transformer_subfolder or "",
            torch_dtype=torch.bfloat16,
        )
        pipe = DiffusionPipeline.from_pretrained(  # type: ignore[no-untyped-call]
            spec.base_hf_id, transformer=transformer, torch_dtype=torch.bfloat16
        )
        pipe.enable_model_cpu_offload()
        return pipe

    quantization_config = PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs=cast(
            dict[str, Any],
            {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.float16,
            },
        ),
        components_to_quantize=["transformer"],
    )
    pipe = DiffusionPipeline.from_pretrained(  # type: ignore[no-untyped-call]
        spec.hf_id,
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
    )
    pipe.enable_model_cpu_offload()
    return pipe


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


class DiffusersMediaWorker:
    """Owns at most one diffusers pipeline at a time (max_concurrent_gen = 1)."""

    def __init__(
        self,
        output_dir: Path,
        pipeline_factory: Callable[[ModelSpec], Any] | None = None,
    ) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._factory = pipeline_factory or _default_pipeline_factory
        self._pipe: Any | None = None
        self._loaded_name: str | None = None
        self._task_pipes: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    def loaded(self) -> set[str]:
        return {self._loaded_name} if self._loaded_name else set()

    async def load(self, name: str, spec: ModelSpec) -> None:
        async with self._lock:
            if self._loaded_name == name:
                return
            if self._loaded_name is not None:
                self._pipe = None
                self._loaded_name = None
                self._task_pipes.clear()
                await asyncio.to_thread(_release_gpu)
            self._pipe = await asyncio.to_thread(self._factory, spec)
            self._loaded_name = name

    async def unload(self, name: str) -> None:
        async with self._lock:
            if self._loaded_name != name:
                return
            self._pipe = None
            self._loaded_name = None
            self._task_pipes.clear()
            await asyncio.to_thread(_release_gpu)

    def _task_pipe(self, task: str) -> Any:
        if task in self._task_pipes:
            return self._task_pipes[task]
        pipe = self._pipe
        if pipe is None:
            raise RuntimeError("no media model loaded")
        name = self._loaded_name or ""
        if task == "edit":
            cls = edit_pipeline_class(name)
            action = "edit"
        else:
            cls = animate_pipeline_class(name)
            action = "animate"
        import inspect

        params = inspect.signature(cls.__init__).parameters
        accepts_any = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        components = getattr(pipe, "components", {})
        kwargs = (
            components
            if accepts_any
            else {key: value for key, value in components.items() if key in params}
        )
        try:
            composed = cls(**kwargs)
        except (TypeError, ValueError) as exc:
            raise ConstraintViolation(
                f"cannot {action} with '{name}': {exc}"
            ) from exc
        self._task_pipes[task] = composed
        return composed

    def _generate_kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        kwargs = {key: value for key, value in params.items() if value is not None}
        if "seed" in kwargs:
            kwargs["generator"] = _generator(int(kwargs.pop("seed")))
        if self._loaded_name == "flux-schnell":
            kwargs.setdefault("guidance_scale", 0.0)
        return kwargs

    async def generate_image(self, prompt: str, steps: int, **params: Any) -> Path:
        async with self._lock:
            pipe = self._pipe
            if pipe is None:
                raise RuntimeError("no media model loaded")
            result = await asyncio.to_thread(
                pipe, prompt=prompt, num_inference_steps=steps, **self._generate_kwargs(params)
            )
            image = result.images[0]
            path = self._output_dir / f"image-{int(time.time())}.png"
            await asyncio.to_thread(image.save, path)
            return path

    async def generate_video(self, prompt: str, steps: int, **params: Any) -> Path:
        async with self._lock:
            pipe = self._pipe
            if pipe is None:
                raise RuntimeError("no media model loaded")
            result = await asyncio.to_thread(
                pipe, prompt=prompt, num_inference_steps=steps, **self._generate_kwargs(params)
            )
            frames = result.frames[0]
            path = self._output_dir / f"video-{int(time.time())}.mp4"
            await asyncio.to_thread(_save_video, frames, path)
            return path


    async def edit_image(
        self, image: bytes, prompt: str, steps: int, strength: float, **params: Any
    ) -> Path:
        async with self._lock:
            if self._pipe is None:
                raise RuntimeError("no media model loaded")
            pipe = await asyncio.to_thread(self._task_pipe, "edit")
            pil_image = await asyncio.to_thread(_open_image, image)
            result = await asyncio.to_thread(
                pipe,
                image=pil_image,
                prompt=prompt,
                num_inference_steps=steps,
                strength=strength,
                **self._generate_kwargs(params),
            )
            out = result.images[0]
            path = self._output_dir / f"edit-{int(time.time() * 1000)}.png"
            await asyncio.to_thread(out.save, path)
            return path

    async def animate_image(
        self, image: bytes, prompt: str, steps: int, **params: Any
    ) -> Path:
        async with self._lock:
            if self._pipe is None:
                raise RuntimeError("no media model loaded")
            pipe = await asyncio.to_thread(self._task_pipe, "animate")
            pil_image = await asyncio.to_thread(_open_image, image)
            result = await asyncio.to_thread(
                pipe,
                image=pil_image,
                prompt=prompt,
                num_inference_steps=steps,
                **self._generate_kwargs(params),
            )
            frames = result.frames[0]
            path = self._output_dir / f"anim-{int(time.time() * 1000)}.mp4"
            await asyncio.to_thread(_save_video, frames, path)
            return path


def _generator(seed: int) -> Any:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.Generator(device=device).manual_seed(seed)


def _save_video(frames: Any, path: Path) -> None:
    from diffusers.utils import export_to_video  # type: ignore[attr-defined]

    export_to_video(frames, str(path))


class FakeMediaWorker:
    """Test double recording every call."""

    def __init__(self, image_path: Path | None = None, video_path: Path | None = None) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self._loaded: set[str] = set()
        self._image_path = image_path or Path("/tmp/fake.png")
        self._video_path = video_path or Path("/tmp/fake.mp4")

    def loaded(self) -> set[str]:
        return set(self._loaded)

    async def load(self, name: str, spec: ModelSpec) -> None:
        self.calls.append(("load", name))
        self._loaded.add(name)

    async def unload(self, name: str) -> None:
        self.calls.append(("unload", name))
        self._loaded.discard(name)

    async def generate_image(self, prompt: str, steps: int, **params: Any) -> Path:
        self.calls.append(("image", prompt, params))
        return self._image_path

    async def generate_video(self, prompt: str, steps: int, **params: Any) -> Path:
        self.calls.append(("video", prompt, params))
        return self._video_path

    async def edit_image(
        self, image: bytes, prompt: str, steps: int, strength: float, **params: Any
    ) -> Path:
        self.calls.append(("edit", prompt, {**params, "strength": strength}, len(image)))
        return self._image_path

    async def animate_image(
        self, image: bytes, prompt: str, steps: int, **params: Any
    ) -> Path:
        self.calls.append(("animate", prompt, params, len(image)))
        return self._video_path


def make_media_worker(data_dir: Path) -> MediaWorker:
    """Pick the diffusers worker only when torch/diffusers are installed (GPU box)."""
    import importlib.util

    if importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"):
        return DiffusersMediaWorker(data_dir / "media")
    return StubMediaWorker()
