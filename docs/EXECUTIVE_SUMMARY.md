# Executive Summary

**Project:** xnch-llm — LLM stack orchestrator for the RTX 3090 box (Node B)
**Location:** `~/xnchSystems/llm-stack/` (developed on the Mac, deployed to Node B)
**Status:** Deployed and verified on Node B · 107 tests passing · ruff + mypy strict clean
**Date:** 2026-12-08

## What was built

A single daemon (`xnch-llmd`) that owns every llama.cpp model-server process on the RTX 3090 and
enforces a strict VRAM budget across six predefined stack profiles. Three thin clients sit on
top: a REST API, the `xnch-llm` CLI, and a Gradio UI. All state lives in the daemon (SQLite), so
the UI can restart without dropping models.

| Layer | Delivered |
|---|---|
| Orchestrator | Stack activate/deactivate, diff-based switching, VRAM guard (3 GB reserve), mutex + generative-model limits, idle reaper, rollback on failed switches |
| Process manager | llama-server lifecycle (start/health/stop, SIGTERM → SIGKILL), log capture, port-collision protection, only daemon-owned PIDs are ever signalled |
| Interfaces | REST (chat/security/webui/media/status/stacks/models/events/sessions), `xnch-llm` CLI, Gradio 6-tab UI |
| State | SQLite: model status, active stack, event log, chat sessions |
| Integrations | RAG via the `ragd` service (`POST /search`, verified live); diffusers media worker (txt2img, video, img2img edit verified with Flux, `Wan2.2`/`Qwen-2.1` edit pending); CPU audio worker (Kokoro TTS + Whisper-tiny STT) with `/audio/*`, CLI and UI tab; 0.5B abliterated prompt enhancer (`/media/prompt`); opt-in tool calling with `web_search` + `fetch_url` (SSRF-guarded), DDG/SearxNG/Tavily backends |
| Config | 9-model registry, 6 stack profiles, constraints, settings as YAML |

## Key decisions

- **Daemon + thin clients** over a monolith or Docker Compose: one owner of VRAM, headless-capable,
  UI restarts don't drop models.
- **Seven stacks** (all-in-one, max-security, reasoning, media, webui-dev, agentic, uncensored-media) per the final
  planning docs, reconciled from a set of conflicting drafts.
- **UI-TARS removed** at the user's request; freed headroom went to Security 32K (Stack 1) and
  Ornith 32K (Stack 2). The mutex mechanism remains configurable.
- **Fixed per-model ports** (8080–8084) instead of the drafts' port reuse.
- **RAG and media generation stay external seams** (ragd HTTP, diffusers worker) rather than
  being baked into the orchestrator.
- **Real llama.cpp flags only** (`--cache-type-k/v`, `-b`, `--parallel`, YaRN options); the drafts'
  shorthand (`-kvq`, `-cram`) was normalized.

## Verified on Node B (RTX 3090, 48 GB RAM)

- llama.cpp built with CUDA inside the project (CUDA 12.0); inference proven on the GPU.
- 39 GB of GGUFs downloaded: Ornith-1.5-9B, Qwen2.5-7B-abliterated, Qwen3-14B, Qwen2.5-Coder-14B.
- End-to-end: daemon → llama-server → Ornith on GPU → correct chat answer → clean unload.
- RAG: `use_rag` returned real sources with citations from ragd; a down ragd degrades to a
  warning instead of failing the request.
- Daemon runs under systemd on `127.0.0.1:8765`; the Mac reaches it via SSH tunnel, and the
  Gradio UI was verified from the Mac (HTTP 200).

## Not yet in place

- **Audio (done)**: Kokoro-82M TTS and Whisper-tiny STT run on the CPU via `/audio/synthesize` and
  `/audio/transcribe` (CLI `speak`/`transcribe`, Audio tab in the UI); verified live with zero VRAM.
- **Media generation**: FLUX.1-schnell, CHROMA1-HD and Wan2.2-TI2V-5B are downloaded and verified
  live (peaks: Flux 14.4 GB, Chroma 14.0 GB, Wan 15.8 GB total GPU use); stack 7
  (uncensored-media) loads one media model at a time. Details for Flux: FLUX.1-schnell verified: 
  `/media/image` generated a 1024x1024 PNG at a measured peak of 14.4 GB total GPU use (ours ~11 GB
  plus foreign workloads), and unload releases it. Wan2.1 weights are not downloaded yet (the
  `wan21-1.3b` hf_id now points at the Diffusers-layout repo); `/media/video` remains untested.
- **RAG ingestion UI**: ingestion stays in the separate ragd project.

## Next steps

1. Download Wan2.1 weights when video generation is wanted, then verify `/media/video`.
2. Add Gradio auth for LAN exposure if the daemon is ever bound beyond localhost.
