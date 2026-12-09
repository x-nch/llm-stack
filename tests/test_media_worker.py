import asyncio
import threading
from pathlib import Path

import pytest

from xnch_llm.config import ModelSpec
from xnch_llm.daemon.media_worker import DiffusersMediaWorker

SPEC = ModelSpec(kind="diffusers", hf_id="x", weight_mb=8000)


class FakeImage:
    def __init__(self, log):
        self._log = log

    def save(self, path):
        self._log.append(("save", str(path)))
        Path(path).write_bytes(b"png")


class FakeResult:
    def __init__(self, log):
        self.images = [FakeImage(log)]


class FakePipeline:
    def __init__(self, log):
        self._log = log

    def __call__(self, prompt, num_inference_steps, **kwargs):
        self._log.append(("generate", prompt, num_inference_steps, kwargs))
        return FakeResult(self._log)


class BlockingPipeline:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, prompt, num_inference_steps, **kwargs):
        self.started.set()
        self.release.wait(timeout=5)
        return FakeResult([])


async def test_load_generate_unload(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("flux-schnell", SPEC)
    assert worker.loaded() == {"flux-schnell"}
    path = await worker.generate_image("a cat", steps=4)
    assert path.exists()
    assert log[0][:3] == ("generate", "a cat", 4)
    await worker.unload("flux-schnell")
    assert worker.loaded() == set()


async def test_flux_schnell_uses_zero_guidance(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("flux-schnell", SPEC)
    await worker.generate_image("a cat", steps=4)
    assert log[0][3]["guidance_scale"] == 0.0


async def test_non_schnell_model_gets_no_guidance_override(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("wan21-1.3b", SPEC)
    await worker.generate_image("a cat", steps=4)
    assert "guidance_scale" not in log[0][3]


async def test_generate_does_not_block_event_loop(tmp_path):
    pipe = BlockingPipeline()
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: pipe)
    await worker.load("flux-schnell", SPEC)
    gen = asyncio.create_task(worker.generate_image("x", steps=1))
    assert await asyncio.to_thread(pipe.started.wait, 5)
    ticks = 0
    for _ in range(5):
        await asyncio.sleep(0.01)
        ticks += 1
    assert ticks == 5
    assert not gen.done()
    pipe.release.set()
    await gen


async def test_unload_waits_for_running_generation(tmp_path):
    pipe = BlockingPipeline()
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: pipe)
    await worker.load("flux-schnell", SPEC)
    gen = asyncio.create_task(worker.generate_image("x", steps=1))
    assert await asyncio.to_thread(pipe.started.wait, 5)
    unload = asyncio.create_task(worker.unload("flux-schnell"))
    await asyncio.sleep(0.05)
    assert not unload.done()
    assert worker.loaded() == {"flux-schnell"}
    pipe.release.set()
    await gen
    await unload
    assert worker.loaded() == set()


async def test_loading_second_model_unloads_first(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("flux-schnell", SPEC)
    await worker.load("wan21-14b", SPEC)
    assert worker.loaded() == {"wan21-14b"}


def test_make_media_worker_falls_back_to_stub(monkeypatch, tmp_path):
    from xnch_llm.daemon import media_worker as mw

    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert isinstance(mw.make_media_worker(tmp_path), mw.StubMediaWorker)


async def test_generate_forwards_params_and_seed(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("chroma1-hd", SPEC)
    await worker.generate_image(
        "a cat",
        steps=4,
        negative_prompt="blurry",
        guidance_scale=4.5,
        seed=7,
        width=768,
        height=512,
    )
    kwargs = log[0][3]
    assert kwargs["negative_prompt"] == "blurry"
    assert kwargs["guidance_scale"] == 4.5
    assert kwargs["width"] == 768
    assert kwargs["height"] == 512
    assert "generator" in kwargs


async def test_generate_drops_none_params(tmp_path):
    log: list = []
    worker = DiffusersMediaWorker(tmp_path / "out", pipeline_factory=lambda spec: FakePipeline(log))
    await worker.load("chroma1-hd", SPEC)
    await worker.generate_image("a cat", steps=4, negative_prompt=None, seed=None)
    assert log[0][3] == {}


def _png_bytes(size=(64, 64)) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, format="PNG")
    return buf.getvalue()


class FakeComponentsPipeline(FakePipeline):
    def __init__(self, log):
        super().__init__(log)
        self.components = {"transformer": "T", "scheduler": "S", "unused": "U"}


def test_pipeline_class_selection():
    from diffusers import FluxImg2ImgPipeline, QwenImageImg2ImgPipeline, WanImageToVideoPipeline

    from xnch_llm.daemon.media_worker import animate_pipeline_class, edit_pipeline_class
    from xnch_llm.errors import ConstraintViolation

    assert edit_pipeline_class("qwen-image-uncensored") is QwenImageImg2ImgPipeline
    assert edit_pipeline_class("flux-schnell") is FluxImg2ImgPipeline
    assert animate_pipeline_class("wan22-5b") is WanImageToVideoPipeline
    with pytest.raises(ConstraintViolation, match="image editing"):
        edit_pipeline_class("ornith")


async def test_edit_image_runs_composed_pipeline(tmp_path, monkeypatch):
    from xnch_llm.daemon import media_worker as mw

    log: list = []

    class ComposedFake:
        def __init__(self, transformer=None, scheduler=None):
            assert transformer == "T"
            assert scheduler == "S"

        def __call__(self, image, prompt, num_inference_steps, strength, **kwargs):
            log.append(("edit", prompt, num_inference_steps, strength, kwargs, image.size))
            return FakeResult(log)

    monkeypatch.setattr(mw, "edit_pipeline_class", lambda name: ComposedFake)
    worker = DiffusersMediaWorker(
        tmp_path / "out", pipeline_factory=lambda spec: FakeComponentsPipeline(log)
    )
    await worker.load("qwen-image-uncensored", SPEC)
    path = await worker.edit_image(_png_bytes(), "make it night", steps=10, strength=0.6, seed=3)
    assert path.exists()
    edit_call = next(entry for entry in log if entry[0] == "edit")
    assert edit_call[1] == "make it night"
    assert edit_call[2] == 10
    assert edit_call[3] == 0.6
    assert "generator" in edit_call[4]
    assert edit_call[5] == (64, 64)


async def test_edit_composition_failure_raises_constraint(tmp_path, monkeypatch):
    from xnch_llm.daemon import media_worker as mw
    from xnch_llm.errors import ConstraintViolation

    class Boom:
        def __init__(self, **kwargs):
            raise TypeError("unexpected keyword")

    monkeypatch.setattr(mw, "edit_pipeline_class", lambda name: Boom)
    worker = DiffusersMediaWorker(
        tmp_path / "out", pipeline_factory=lambda spec: FakeComponentsPipeline([])
    )
    await worker.load("qwen-image-uncensored", SPEC)
    with pytest.raises(ConstraintViolation, match="cannot edit"):
        await worker.edit_image(_png_bytes(), "x", steps=1, strength=0.5)


async def test_animate_image_runs_composed_pipeline(tmp_path, monkeypatch):
    from xnch_llm.daemon import media_worker as mw

    log: list = []

    class ComposedFake:
        def __init__(self, transformer=None, scheduler=None):
            pass

        def __call__(self, image, prompt, num_inference_steps, **kwargs):
            log.append(("animate", prompt, num_inference_steps))
            return type("R", (), {"frames": [[object()]]})()

    monkeypatch.setattr(mw, "animate_pipeline_class", lambda name: ComposedFake)
    monkeypatch.setattr(mw, "_save_video", lambda frames, path: path.write_bytes(b"mp4"))
    worker = DiffusersMediaWorker(
        tmp_path / "out", pipeline_factory=lambda spec: FakeComponentsPipeline(log)
    )
    await worker.load("wan22-5b", SPEC)
    path = await worker.animate_image(_png_bytes(), "waves", steps=4)
    assert path.exists()
    assert log == [("animate", "waves", 4)]
