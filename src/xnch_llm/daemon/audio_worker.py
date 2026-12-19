import asyncio
import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from ..config import ModelSpec

SAMPLE_RATE = 24000
WHISPER_SAMPLE_RATE = 16000


class AudioWorker(Protocol):
    def loaded(self) -> set[str]: ...

    async def load(self, name: str, spec: ModelSpec) -> None: ...

    async def unload(self, name: str) -> None: ...

    async def synthesize(self, text: str, voice: str, speed: float) -> Path: ...

    async def transcribe(self, audio: bytes, language: str | None = None) -> str: ...


class StubAudioWorker:
    """Placeholder worker: audio is not installed."""

    def loaded(self) -> set[str]:
        return set()

    async def load(self, name: str, spec: ModelSpec) -> None:
        raise NotImplementedError("audio worker not installed")

    async def unload(self, name: str) -> None:
        return None

    async def synthesize(self, text: str, voice: str, speed: float) -> Path:
        raise NotImplementedError("audio worker not installed")

    async def transcribe(self, audio: bytes, language: str | None = None) -> str:
        raise NotImplementedError("audio worker not installed")


def _default_tts_factory() -> Any:
    from kokoro import KPipeline

    return KPipeline(lang_code="a", device="cpu")


def _default_stt_factory() -> Any:
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=-1)


def _write_wav(path: Path, audio: Any, sample_rate: int) -> None:
    import soundfile as sf

    sf.write(path, audio, sample_rate)


def _synthesize(pipe: Any, output_dir: Path, text: str, voice: str, speed: float) -> Path:
    import numpy as np

    chunks: list[Any] = []
    for result in pipe(text, voice=voice, speed=speed):
        if result.audio is not None:
            chunks.append(result.audio.numpy())
    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype="float32")
    path = output_dir / f"tts-{int(time.time() * 1000)}.wav"
    _write_wav(path, audio, SAMPLE_RATE)
    return path


def _load_mms(hf_id: str) -> Any:
    from transformers import AutoTokenizer, VitsModel

    return (VitsModel.from_pretrained(hf_id), AutoTokenizer.from_pretrained(hf_id))


def _synthesize_mms(pair: Any, output_dir: Path, text: str) -> Path:
    import torch

    model, tokenizer = pair
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        waveform = model(**inputs).waveform
    audio = waveform.squeeze().cpu().numpy().astype("float32")
    path = output_dir / f"tts-kn-{int(time.time() * 1000)}.wav"
    _write_wav(path, audio, model.config.sampling_rate)
    return path


def _load_faster_whisper(hf_id: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(hf_id, device="cpu", compute_type="int8")


def _transcribe_faster_whisper(model: Any, audio: bytes, language: str | None) -> str:
    samples, sample_rate = _decode(audio)
    samples = _resample(samples, sample_rate, WHISPER_SAMPLE_RATE)
    segments, _info = model.transcribe(
        samples, language=language, beam_size=5, vad_filter=True
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


def _decode(data: bytes) -> tuple[Any, int]:
    import soundfile as sf

    audio, sample_rate = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sample_rate


def _resample(audio: Any, source_rate: int, target_rate: int) -> Any:
    import numpy as np

    if source_rate == target_rate:
        return audio
    target_len = int(len(audio) * target_rate / source_rate)
    if target_len <= 0:
        return np.zeros(1, dtype="float32")
    x_old = np.linspace(0, len(audio), num=len(audio), endpoint=False)
    x_new = np.linspace(0, len(audio), num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype("float32")


def _transcribe(pipe: Any, audio: bytes) -> str:
    samples, sample_rate = _decode(audio)
    samples = _resample(samples, sample_rate, WHISPER_SAMPLE_RATE)
    result = pipe(samples)
    return str(result["text"]).strip()


class RealAudioWorker:
    """CPU audio worker: Kokoro TTS and Whisper STT, one pipeline per model."""

    def __init__(
        self,
        output_dir: Path,
        tts_factory: Callable[[], Any] | None = None,
        stt_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._tts_factory = tts_factory or _default_tts_factory
        self._stt_factory = stt_factory or _default_stt_factory
        self._pipelines: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    def loaded(self) -> set[str]:
        return set(self._pipelines)

    async def load(self, name: str, spec: ModelSpec) -> None:
        async with self._lock:
            if name in self._pipelines:
                return
            if name == "kokoro":
                self._pipelines[name] = await asyncio.to_thread(self._tts_factory)
            elif "mms" in name:
                self._pipelines[name] = await asyncio.to_thread(_load_mms, spec.hf_id)
            elif "large" in name:
                self._pipelines[name] = await asyncio.to_thread(_load_faster_whisper, spec.hf_id)
            else:
                self._pipelines[name] = await asyncio.to_thread(self._stt_factory)

    async def unload(self, name: str) -> None:
        async with self._lock:
            self._pipelines.pop(name, None)

    async def synthesize(self, text: str, voice: str, speed: float) -> Path:
        async with self._lock:
            mms = self._pipelines.get("mms-tts-kan")
            if mms is not None and voice.lower() in ("kn", "kan", "kannada"):
                return await asyncio.to_thread(_synthesize_mms, mms, self._output_dir, text)
            pipe = self._pipelines.get("kokoro")
            if pipe is None:
                raise RuntimeError("kokoro not loaded")
            return await asyncio.to_thread(
                _synthesize, pipe, self._output_dir, text, voice, speed
            )

    async def transcribe(self, audio: bytes, language: str | None = None) -> str:
        async with self._lock:
            fw = self._pipelines.get("whisper-large-v3")
            if fw is not None:
                return await asyncio.to_thread(_transcribe_faster_whisper, fw, audio, language)
            pipe = self._pipelines.get("whisper-tiny")
            if pipe is None:
                raise RuntimeError("no whisper model loaded")
            return await asyncio.to_thread(_transcribe, pipe, audio)


class FakeAudioWorker:
    """Test double recording every call."""

    def __init__(self, wav_path: Path | None = None, transcript: str = "") -> None:
        self.calls: list[tuple[str, Any]] = []
        self._loaded: set[str] = set()
        self._wav_path = wav_path or Path("/tmp/fake.wav")
        self._transcript = transcript

    def loaded(self) -> set[str]:
        return set(self._loaded)

    async def load(self, name: str, spec: ModelSpec) -> None:
        self.calls.append(("load", name))
        self._loaded.add(name)

    async def unload(self, name: str) -> None:
        self.calls.append(("unload", name))
        self._loaded.discard(name)

    async def synthesize(self, text: str, voice: str, speed: float) -> Path:
        self.calls.append(("tts", text))
        return self._wav_path

    async def transcribe(self, audio: bytes, language: str | None = None) -> str:
        self.calls.append(("stt", len(audio)))
        return self._transcript


def make_audio_worker(data_dir: Path) -> AudioWorker:
    """Pick the real audio worker only when kokoro/soundfile/transformers are installed."""
    import importlib.util

    if (
        importlib.util.find_spec("kokoro")
        and importlib.util.find_spec("soundfile")
        and importlib.util.find_spec("transformers")
    ):
        return RealAudioWorker(data_dir / "audio")
    return StubAudioWorker()
