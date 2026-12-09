# Media Editing + Image-to-Video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From the Media Gen UI (and REST), upload or reuse a generated image, then edit it (img2img) or animate it (image-to-video), reusing the already-loaded stack 7 weights.

**Architecture:** The media worker composes task pipelines (`QwenImageImg2ImgPipeline`, `FluxImg2ImgPipeline`, `WanImageToVideoPipeline`) from the components of the already-loaded pipeline, so no second copy of the weights is loaded. New multipart endpoints mirror `/audio/transcribe`. UI adds an input image box, strength control, Edit/Animate buttons and "Use last result".

**Tech Stack:** diffusers 0.43, PIL, FastAPI multipart, Gradio 6, pytest.

**Spec:** `docs/superpowers/plans/2026-12-09-stack7-uncensored-media.md` (stack 7 context).

## Global Constraints

- One generative model loaded at a time; 3 GB VRAM reserve; never push total GPU use past ~19 GB without measurement.
- If the Qwen 2.1 transformer is rejected by the edit pipeline: **stop and report** (user decision) - no Flux fallback.
- Only daemon-spawned PIDs may be signalled.

---

### Task 1: Worker protocol + pipeline composition

**Files:** Modify `src/xnch_llm/daemon/media_worker.py`; Test `tests/test_media_worker.py`.

**Interfaces:**
- Produces: protocol methods `edit_image(image: bytes, prompt: str, steps: int, strength: float, **params: Any) -> Path` and `animate_image(image: bytes, prompt: str, steps: int, **params: Any) -> Path`; helpers `edit_pipeline_class(name: str) -> type[Any]`, `animate_pipeline_class(name: str) -> type[Any]`.

- [ ] **Step 1: failing tests**: selection helpers (qwen→edit, flux→edit, wan→animate, ornith→ConstraintViolation); composition reuses `pipe.components` filtered to the class signature; composed pipeline receives prompt/steps/strength/kwargs and a decoded PIL image; composition TypeError → ConstraintViolation.
- [ ] **Step 2: run** `.venv/bin/pytest tests/test_media_worker.py -v` → FAIL.
- [ ] **Step 3: implement** `_task_pipes` cache cleared on load/unload, `_task_pipe(task)` with signature filtering, `edit_image`/`animate_image` under the lock via `to_thread`, `_open_image` helper, fake worker records calls.
- [ ] **Step 4: run** → PASS.

### Task 2: API endpoints

**Files:** Modify `src/xnch_llm/daemon/app.py`; Test `tests/test_api.py`.

- [ ] **Step 1: failing tests**: `/media/edit` forwards prompt/strength/seed to the fake worker; `/media/animate` forwards; stub → 501; garbage image bytes → 400.
- [ ] **Step 2: run** → FAIL.
- [ ] **Step 3: implement** multipart endpoints with `Annotated[UploadFile, File()]` + `Form` fields, PIL validation (400), model defaults `qwen-image-uncensored` (edit) / `wan22-5b` (animate), `{path, url, model}` responses.
- [ ] **Step 4: run** → PASS.

### Task 3: Client + UI

**Files:** Modify `src/xnch_llm/clients/rest.py`, `src/xnch_llm/ui/app.py`; Test `tests/test_rest_client.py`.

- [ ] **Step 1: failing test**: `edit_image` posts multipart to `/media/edit` with form data.
- [ ] **Step 2: implement** `edit_image`/`animate_image` client methods; UI input image box, strength slider, Edit/Animate buttons, "Use last result".
- [ ] **Step 3:** `ruff check .`, `mypy src/`, full suite.

### Task 4: Live GPU verification

- [ ] Load `qwen-image-uncensored`; edit a generated PNG (strength 0.6, 20 steps) → valid PNG, VRAM sampled. **Incompatibility → stop and report.**
- [ ] Unload; load `wan22-5b`; animate a PNG → valid MP4 (ffprobe), VRAM sampled; calibrate `weight_mb` if needed.
- [ ] Restore UI + image model for the user.

### Task 5: Docs + gates

- [ ] Update `docs/EXECUTIVE_SUMMARY.md`, `docs/GETTING_STARTED.md`; final `.venv/bin/ruff check .`, `.venv/bin/mypy src/`, `.venv/bin/pytest`.
