import io

import pytest

from xnch_llm.config import ModelSpec
from xnch_llm.daemon.audio_worker import (
    FakeAudioWorker,
    RealAudioWorker,
    StubAudioWorker,
)

sf = pytest.importorskip("soundfile")
np = pytest.importorskip("numpy")

KOKORO = ModelSpec(kind="cpu", hf_id="hexgrad/Kokoro-82M")
WHISPER = ModelSpec(kind="cpu", hf_id="openai/whisper-tiny")


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def numpy(self):
        return np.array(self._values, dtype="float32")


class FakeChunk:
    def __init__(self, values):
        self.audio = FakeTensor(values)


def fake_tts_factory():
    def tts(text, voice=None, speed=1):
        yield FakeChunk([0.1, 0.2])
        yield FakeChunk([0.3])

    return tts


class FakeStt:
    def __init__(self):
        self.received = None

    def __call__(self, audio):
        self.received = audio
        return {"text": "hello"}


async def test_synthesize_writes_wav(tmp_path):
    worker = RealAudioWorker(tmp_path, tts_factory=fake_tts_factory, stt_factory=FakeStt)
    await worker.load("kokoro", KOKORO)
    assert worker.loaded() == {"kokoro"}
    path = await worker.synthesize("hi", voice="af_heart", speed=1.0)
    assert path.exists()
    data, sample_rate = sf.read(path)
    assert sample_rate == 24000
    assert len(data) == 3
    await worker.unload("kokoro")
    assert worker.loaded() == set()


async def test_transcribe_resamples_to_16k(tmp_path):
    stt = FakeStt()
    worker = RealAudioWorker(tmp_path, tts_factory=fake_tts_factory, stt_factory=lambda: stt)
    await worker.load("whisper-tiny", WHISPER)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(8000, dtype="float32"), 8000, format="WAV")
    text = await worker.transcribe(buf.getvalue())
    assert text == "hello"
    assert abs(len(stt.received) - 16000) <= 1


async def test_generate_requires_loaded_model(tmp_path):
    worker = RealAudioWorker(tmp_path, tts_factory=fake_tts_factory, stt_factory=FakeStt)
    with pytest.raises(RuntimeError, match="not loaded"):
        await worker.synthesize("hi", voice="af_heart", speed=1.0)
    with pytest.raises(RuntimeError, match="no whisper model loaded"):
        await worker.transcribe(b"x")


async def test_stub_worker_reports_not_installed():
    stub = StubAudioWorker()
    assert stub.loaded() == set()
    with pytest.raises(NotImplementedError, match="audio worker not installed"):
        await stub.synthesize("hi", voice="af_heart", speed=1.0)
    with pytest.raises(NotImplementedError, match="audio worker not installed"):
        await stub.transcribe(b"x")


async def test_fake_worker_records_calls(tmp_path):
    fake = FakeAudioWorker(wav_path=tmp_path / "x.wav", transcript="hey")
    await fake.load("kokoro", KOKORO)
    path = await fake.synthesize("hi", voice="af_heart", speed=1.0)
    assert path == tmp_path / "x.wav"
    assert await fake.transcribe(b"x") == "hey"
    assert fake.calls == [("load", "kokoro"), ("tts", "hi"), ("stt", 1)]
    await fake.unload("kokoro")
    assert fake.loaded() == set()


def test_make_audio_worker_falls_back_to_stub(monkeypatch, tmp_path):
    from xnch_llm.daemon import audio_worker as aw

    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert isinstance(aw.make_audio_worker(tmp_path), aw.StubAudioWorker)
