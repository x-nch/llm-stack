# Stack 7: Uncensored Media Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stack 7 (uncensored image + video generation, one media model loaded at a time), schedule the idle reaper, and give the Media Gen UI a model picker with video output.

**Architecture:** Pure config for the stack itself (models.yaml + stack7.yaml); the existing orchestrator media branch already load-unloads diffusers models under `max_concurrent_gen: 1`. Code changes only where gaps were found: the idle reaper is never scheduled, and the UI media tab has no model/video controls.

**Tech Stack:** Python 3.12, FastAPI, diffusers 0.43 (`ChromaPipeline`, `WanPipeline` verified present), Gradio 6, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-llm-stack-orchestrator-design.md` (stack-4 media pattern, extended), research verified live: `lodestones/Chroma1-HD` (Apache 2.0, image) and `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache 2.0, video).

## Global Constraints

- RTX 3090 24 GB; 3 GB reserve; never push total GPU use past ~19 GB.
- Only daemon-spawned PIDs may be signalled.
- One generative model loaded at a time (`max_concurrent_gen: 1`).
- Legal line regardless of model: no minors, no non-consenting real people.
- No git commits unless asked.

## Review Focus

1. Chroma's T5 encoder transient peak vs its `weight_mb` estimate (same class of risk as Flux).
2. Wan 2.2 5B at default 720p/81 frames may OOM on 24 GB even with offload → fall back to smaller resolution/frames.
3. bitsandbytes NF4 on Wan's transformer + CPU offload may be unsupported → fall back to fp16 + offload for video.
3. Idle reaper must not unload a model mid-generation (worker lock already serializes; reaper takes orchestrator lock per stop).
4. UI dropdown populated from a down daemon must not break UI startup.

---

### Task 1: Config for stack 7

**Files:** Modify `config/models.yaml`, `config/settings.yaml`; Create `config/stacks/stack7.yaml`; Test `tests/test_config.py`.

**Interfaces:** Produces model names `chroma1-hd`, `wan22-5b`; stack id 7; settings field `reaper_interval_s: int = 60`.

- [ ] **Step 1: failing test** in `tests/test_config.py`: `assert cfg.stacks[7].name == "uncensored-media"`, `assert cfg.models["chroma1-hd"].kind == ModelKind.DIFFUSERS`, `assert cfg.models["wan22-5b"].kind == ModelKind.DIFFUSERS`, `assert cfg.settings.reaper_interval_s == 60`. Run: `.venv/bin/pytest tests/test_config.py -v` → FAIL (KeyError 7).
- [ ] **Step 2: implement** `stack7.yaml` (`id: 7, name: uncensored-media, users: 1`, models `chroma1-hd` and `wan22-5b`, both `idle_timeout_s: 600`); add both diffusers entries to `models.yaml` with initial `weight_mb` guesses (calibrated in Task 5); add `reaper_interval_s: 60` to `settings.yaml` and `Settings.reaper_interval_s: int = 60` in `src/xnch_llm/config.py`.
- [ ] **Step 3:** `.venv/bin/pytest tests/test_config.py -v` → PASS.

### Task 2: Schedule the idle reaper

**Files:** Modify `src/xnch_llm/daemon/orchestrator.py` (add `reaper_loop`), `src/xnch_llm/daemon/app.py` (start/stop in FastAPI lifespan); Test `tests/test_orchestrator.py`.

**Interfaces:** Produces `async def reaper_loop(orch: Orchestrator, interval_s: float) -> None` (infinite loop: sleep, `await orch.reap_idle()`).

- [ ] **Step 1: failing test** `test_reaper_loop_reaps_until_cancelled`: fake orchestrator object with `reap_idle` counting calls; run task at interval 0.01 s; sleep 0.05; cancel; assert count >= 2. Run → FAIL (import error).
- [ ] **Step 2: implement** loop with `while True: await asyncio.sleep(interval_s); await orch.reap_idle()`; wire in `create_app` via `@app.on_event`-free lifespan: start task on startup, cancel on shutdown.
- [ ] **Step 3:** run the test → PASS; full suite green.

### Task 3: Media Gen UI model picker + video

**Files:** Modify `src/xnch_llm/clients/rest.py` (`models()`, `media_video()`), `src/xnch_llm/ui/app.py`; Test `tests/test_ui.py`, `tests/test_rest_client.py`.

**Interfaces:** Produces `RestClient.models() -> dict[str, Any]` (GET /models), `RestClient.media_video(prompt, steps, model) -> dict[str, Any]`.

- [ ] **Step 1: failing tests**: rest client posts `/media/video`; UI blocks contain a `gr.Video` component. Run → FAIL.
- [ ] **Step 2: implement** both client methods; UI Media Gen tab: `gr.Dropdown` of diffusers models from `client.models()` wrapped in try/except (empty on failure), `gr.Radio(["image", "video"])`, outputs `gr.Image` + `gr.Video`, handler dispatches and fetches artifacts.
- [ ] **Step 3:** run tests → PASS; `ruff check .`, `mypy src/`.

### Task 4: Downloads (~64 GB)

**Files:** none (HF cache only).

- [ ] Chroma allowlist (skip duplicate root `Chroma1-HD.safetensors`): `model_index.json transformer/* text_encoder/* tokenizer/* vae/* scheduler/*` via `snapshot_download`.
- [ ] Wan full repo `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (34.2 GB).
- [ ] Verify snapshot sizes and that shards resolve.

### Task 5: Live verification + calibration

**Files:** Modify `config/models.yaml` (measured `weight_mb`).

- [ ] Restart daemon; `POST /stacks/7/activate` (no llama member → stops everything, sets active stack).
- [ ] `POST /media/image {"model": "chroma1-hd", ...}` with VRAM sampling → valid PNG, record peak; set `weight_mb` to measured ours-peak rounded up.
- [ ] `POST /media/video {"model": "wan22-5b"}` → MP4 (fallback to lower res/frames if OOM); record peak; calibrate.
- [ ] Unload both, verify VRAM returns to foreign-only baseline.

### Task 6: Docs + final gates

**Files:** Modify `docs/EXECUTIVE_SUMMARY.md`, `docs/GETTING_STARTED.md`.

- [ ] Document stack 7, model ids/licenses, measured peaks, UI controls, reaper.
- [ ] Final: `.venv/bin/ruff check .`, `.venv/bin/mypy src/`, `.venv/bin/pytest`.
