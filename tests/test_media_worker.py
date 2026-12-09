import asyncio
import threading
from pathlib import Path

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
