from pathlib import Path

import pytest

from xnch_llm.config import ModelKind, ToolMode, load_config
from xnch_llm.errors import ConfigError

CONFIG_DIR = Path(__file__).parent.parent / "config"

MIN_MODELS = """
models:
  ornith: {kind: llama, path: /m/o.gguf, port: 8080, max_ctx: 131072, default_ctx: 8192}
  uitars: {kind: llama, path: /m/u.gguf, port: 8081, max_ctx: 32768, default_ctx: 8192}
"""
MIN_STACK = """
id: 1
name: test
models:
  - {name: ornith, ctx: 8192}
"""


def _write_minimal(base: Path, models_yaml: str = MIN_MODELS, stack1_yaml: str = MIN_STACK) -> None:
    (base / "stacks").mkdir(parents=True, exist_ok=True)
    (base / "models.yaml").write_text(models_yaml)
    (base / "constraints.yaml").write_text("mutex: []\nmax_concurrent_gen: 1\n")
    (base / "settings.yaml").write_text(
        "daemon: {host: 127.0.0.1, port: 8765}\ndata_dir: /tmp/x\n"
        "auth: {enabled: false, username: u, password: ''}\n"
    )
    (base / "stacks" / "stack1.yaml").write_text(stack1_yaml)


def test_loads_full_config():
    cfg = load_config(CONFIG_DIR)
    assert set(cfg.models) >= {"ornith", "security", "qwen3-14b", "coder-14b"}
    assert cfg.models["ornith"].port == 8080
    assert cfg.models["flux-schnell"].kind == ModelKind.DIFFUSERS
    assert cfg.models["flux-schnell"].port is None
    assert cfg.stacks[6].parallel == 5
    assert cfg.stacks[6].main_ctx == 65536
    assert cfg.constraints.mutex == []
    assert cfg.settings.vram_reserve_gb == 3


def test_rejects_duplicate_ports(tmp_path):
    _write_minimal(tmp_path, models_yaml=MIN_MODELS.replace("port: 8081", "port: 8080"))
    with pytest.raises(ConfigError, match="duplicate port"):
        load_config(tmp_path)


def test_rejects_unknown_stack_model(tmp_path):
    _write_minimal(tmp_path, stack1_yaml=MIN_STACK.replace("name: ornith", "name: nope"))
    with pytest.raises(ConfigError, match="unknown model"):
        load_config(tmp_path)


def test_rejects_ctx_over_max(tmp_path):
    _write_minimal(tmp_path, stack1_yaml=MIN_STACK.replace("ctx: 8192", "ctx: 999999"))
    with pytest.raises(ConfigError, match="exceeds max_ctx"):
        load_config(tmp_path)


def test_web_settings_defaults():
    cfg = load_config(CONFIG_DIR)
    assert cfg.settings.web.provider == "auto"
    assert cfg.settings.web.searxng_url == "http://127.0.0.1:8888"
    assert cfg.settings.web.max_results == 5


def test_stack7_uncensored_media():
    cfg = load_config(CONFIG_DIR)
    assert cfg.stacks[7].name == "uncensored-media"
    assert cfg.models["chroma1-hd"].kind == ModelKind.DIFFUSERS
    assert cfg.models["wan22-5b"].kind == ModelKind.DIFFUSERS
    assert cfg.settings.reaper_interval_s == 60


def test_qwen_uncensored_entry():
    cfg = load_config(CONFIG_DIR)
    spec = cfg.models["qwen-image-uncensored"]
    assert spec.kind == ModelKind.DIFFUSERS
    assert spec.base_hf_id == "Qwen/Qwen-Image-2.1"
    assert spec.transformer_subfolder == "qwen-image-2.1-step90000-BF16"
    assert cfg.stacks[7].model("qwen-image-uncensored") is not None


def test_base_hf_id_requires_diffusers_kind():
    from pydantic import ValidationError

    from xnch_llm.config import ModelSpec

    with pytest.raises(ValidationError, match="base_hf_id"):
        ModelSpec(kind="llama", path="/m.gguf", port=8080, base_hf_id="Qwen/Qwen-Image-2.1")


def test_tools_spec_parsed_and_defaulted(tmp_path):
    models = MIN_MODELS.replace(
        "port: 8080", "port: 8080, tools: {mode: native, jinja: true}"
    )
    _write_minimal(tmp_path, models)
    cfg = load_config(tmp_path)
    assert cfg.models["ornith"].tools.mode == ToolMode.NATIVE
    assert cfg.models["ornith"].tools.jinja is True
    assert cfg.models["uitars"].tools.mode == ToolMode.NONE
    assert cfg.models["uitars"].tools.jinja is False


def test_cpu_model_rejects_tool_mode(tmp_path):
    models = MIN_MODELS + "\n  kokoro: {kind: cpu, hf_id: hexgrad/Kokoro-82M, tools: {mode: emulated}}\n"
    _write_minimal(tmp_path, models)
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_rejects_unknown_tool_protocol(tmp_path):
    models = MIN_MODELS.replace(
        "port: 8080", "port: 8080, tools: {mode: emulated, protocol: bogus}"
    )
    _write_minimal(tmp_path, models)
    with pytest.raises(ConfigError, match="protocol"):
        load_config(tmp_path)
