# xnch-llm Architecture

Detailed technical reference for the LLM stack orchestrator running on Node B
(RTX 3090, 24 GB VRAM, 48 GB RAM, Linux). For a high-level pitch see
`EXECUTIVE_SUMMARY.md`; for hands-on usage see `GETTING_STARTED.md`.

## 1. Goals

One daemon (`xnch-llmd`) owns every model-server process on the GPU, enforces a
VRAM budget across predefined stack profiles, and exposes one REST API that the
CLI and Gradio UI consume. Clients never spawn models; all state lives in the
daemon (SQLite), so clients can restart without dropping models.

## 2. Component map

```
CLI (typer)      Gradio UI (:7860)      REST clients
     \                |                  /
      \               v                 /
       +--------> xnch-llmd (:8765) <--+
                  FastAPI daemon
                  |-- Orchestrator ........ stack lifecycle, VRAM guard, constraints
                  |-- ProcessManager ...... llama-server subprocesses
                  |-- MediaWorker ......... diffusers pipelines (GPU)
                  |-- AudioWorker ......... Kokoro TTS + Whisper STT (CPU)
                  |-- ConstraintChecker ... mutex pairs, max concurrent generative models
                  |-- VramProvider ........ nvidia-smi (or fake in tests)
                  |-- StateStore .......... SQLite: model status, events, sessions
                  |-- RagClient ........... HTTP client for ragd
                  |-- web tools ........... search providers + guarded fetch
                  +-- ToolExecutor ........ agent loop for tool calling
```

Source layout (`src/xnch_llm/`):

| Module | Responsibility |
|---|---|
| `config.py` | Pydantic config models, YAML loading, cross-validation |
| `errors.py` | Error taxonomy (`ErrorCode` StrEnum + exception classes) |
| `daemon/app.py` | FastAPI routes, optional basic auth, reaper lifespan |
| `daemon/orchestrator.py` | Stack state machine, VRAM guard, idle reaper |
| `daemon/process_manager.py` | llama-server lifecycle, flag builder, log capture |
| `daemon/media_worker.py` | diffusers pipelines: image, video, edit, animate |
| `daemon/audio_worker.py` | CPU Kokoro TTS + Whisper-tiny STT |
| `daemon/web.py` | Search providers (DDG/SearxNG/Tavily), SSRF-guarded fetch |
| `daemon/tools.py` | Tool schemas, executor, agent loop |
| `daemon/prompt_enhancer.py` | Prompt-enhancement system prompt + JSON parser |
| `daemon/rag.py` | ragd HTTP client + message assembly |
| `daemon/constraints.py` | Mutex and generative-model limit evaluation |
| `daemon/state.py` | SQLite schema and access |
| `daemon/vram.py` | `VramProvider` protocol, nvidia-smi parser, fake provider, estimator |
| `clients/rest.py` | httpx client shared by CLI and UI |
| `cli/main.py` | typer app (`xnch-llm`) |
| `ui/app.py` | Gradio Blocks client |

## 3. Runtime topology

| Service | Address | Managed by |
|---|---|---|
| `xnch-llmd` (daemon) | `127.0.0.1:8765` | systemd unit `xnch-llmd.service` |
| Gradio UI | `127.0.0.1:7860` | user process (`xnch-llm ui`) |
| llama-server (chat models) | 8080, 8082, 8083, 8084, 8085 | spawned by the daemon only |
| SearxNG (web search) | `127.0.0.1:8888` | docker container `xnch-searxng` |
| ragd (retrieval) | `127.0.0.1:8000` | external project, never touched by us |

The systemd unit runs `xnch-llm serve --config-dir /home/x-nch/llm-stack/config`
as user `x-nch` with `WorkingDirectory=/home/x-nch/llm-stack`. Its child
llama-server processes live in the service cgroup; a daemon restart stops them,
and the next stack activation restarts them.

Remote access from the Mac is via SSH tunnels:
`ssh -f -N -L 8765:127.0.0.1:8765 -L 7860:127.0.0.1:7860 node-b`.

## 4. Model registry

`config/models.yaml`. Three kinds:

- **llama** (GGUF via llama-server): fixed port, `max_ctx`, `default_ctx`, `ngl`,
  `weight_mb`, `kv_mb_per_token`, optional `mmproj`/`extra_args`.
- **diffusers** (GPU image/video): `hf_id` (+ optional `base_hf_id`,
  `transformer_subfolder`), `weight_mb`; no port.
- **cpu** (audio): `hf_id`; no port, no VRAM.

Current registry (13 entries): `ornith` (8080), `security` (8082), `qwen3-14b`
(8083), `coder-14b` (8084), `prompt-enhancer` (8085) as llama; `flux-schnell`,
`wan21-14b`, `wan21-1.3b`, `chroma1-hd`, `wan22-5b`, `qwen-image-uncensored` as
diffusers; `kokoro`, `whisper-tiny` as CPU.

## 5. Stack profiles

`config/stacks/stack1.yaml … stack7.yaml`. Only one stack is active at a time;
activation is transactional and idempotent.

| Stack | Name | Purpose |
|---|---|---|
| 1 | all-in-one | Ornith 64K + Security 32K (2 users) |
| 2 | max-security | Security 128K resident + Ornith 32K |
| 3 | reasoning | Qwen3-14B 128K |
| 4 | media | Ornith 16K resident + Flux/Wan load-unload |
| 5 | webui-dev | Coder-14B 128K |
| 6 | agentic | Coder-14B 96K, `--parallel 5` (main 64K + 4 agent slots) |
| 7 | uncensored-media | Chroma1-HD / Wan2.2-5B / Qwen-Image load-unload |

A stack entry may set `ctx`, `resident: true` (never reaped), and
`idle_timeout_s`. Diffusers and CPU members of a stack are not started by
activation: media models are loaded on demand by the `/media/*` endpoints, and
CPU models are kept across stack switches.

## 6. VRAM budget and guard

Usable VRAM ≈ 22 GB; reserve 3 GB (`vram_reserve_gb`) → ~19 GB budget.

- Estimate: `weight_mb + kv_mb_per_token × ctx` (`vram.estimate_mb`).
- Guard before every load (unless forced): `free_mb ≥ estimate_mb + reserve_mb`,
  else HTTP 507 `vram_insufficient` with the exact numbers.
- Actual VRAM comes from `nvidia-smi` (`NvidiaSmiProvider`); tests use
  `FakeVramProvider`.

Measured on Node B: FLUX.1-schnell generation peaked at 14,355 MiB total GPU
use (≈11 GB ours, the rest foreign workloads), producing a 1024×1024 image.
`flux-schnell.weight_mb` was raised from 8000 to 11000 from that measurement.

The guard runs at load time; generation happens later, so concurrent loads
during a long generation are serialized only by the worker lock, not by a GPU
lease (known limitation).

## 7. Orchestrator

`Orchestrator` (`daemon/orchestrator.py`) owns an `asyncio.Lock` and:

- `activate(stack_id, force)`: computes `SwitchPlan(start, stop, keep)` by diffing
  the target stack against running names; llama-only members are started
  (diffusers members are load-unload via media endpoints); mutex conflicts are
  resolved by stopping the running side; `max_concurrent_gen` is enforced;
  stops run before starts; on failure everything started is stopped and a
  `switch_failed` event is recorded (rollback to the previous set is best-effort).
- `deactivate()`: stops all GPU/runtime models but keeps `kind: cpu` models.
- `load_model(name, force)` / `unload_model(name)`: single-model path used by the
  Settings tab, media endpoints and audio endpoints. Routes by kind: llama →
  ProcessManager (VRAM guard), diffusers → MediaWorker (VRAM guard + gen limit),
  cpu → AudioWorker (no guard).
- `status()`: VRAM snapshot, active stack, per-model state. States are live-checked:
  a persisted `running` row with no live process/worker reports `unknown`.
- `reap_idle()`: driven by `reaper_loop` (every `reaper_interval_s`, default 60 s,
  scheduled in the FastAPI lifespan) - unloads non-resident stack models past
  their `idle_timeout_s`.

Startup calls `state.reconcile(live_pids)` so stale rows from a previous daemon
run never masquerade as running.

## 8. Process manager

`ProcessManager` spawns llama-server with `start_new_session=True`:

- Flags: `-m PATH -c CTX -ngl N --port P [--mmproj M] [--parallel N] + extra_args`.
- Health: poll `GET /health` until 200 or `health_timeout_s` (180 s); on failure
  the process is stopped and the log tail is included in the error.
- Stop: SIGTERM to the process group, wait `stop_timeout_s` (10 s), then SIGKILL.
  Only PIDs spawned by this daemon are ever signalled.
- A bound port owned by anything else raises `PortInUse` (409); the foreign
  process is never killed.
- stdout/stderr go to `{data_dir}/logs/{model}.log`.

## 9. Workers

### Media (`media_worker.py`, GPU)
`DiffusersMediaWorker` owns at most one pipeline (`max_concurrent_gen: 1`).
Loads and generations run via `asyncio.to_thread` with the worker lock held, so
the event loop stays responsive and unload cannot free a pipeline mid-call.
Pipelines are NF4-quantized (transformer component) and CPU-offloaded.
Per-model behavior: Flux-schnell uses `guidance_scale=0`; Qwen-Image composes a
base pipeline with a transformer loaded from a subfolder; image editing uses
`QwenImageImg2ImgPipeline`/`FluxImg2ImgPipeline`; image-to-video uses
`WanImageToVideoPipeline`.

### Audio (`audio_worker.py`, CPU)
`RealAudioWorker` keeps one pipeline per model: Kokoro-82M TTS via
`kokoro.KPipeline(lang_code="a", device="cpu")` (24 kHz WAV) and Whisper-tiny
STT via transformers ASR pipeline (`device=-1`), input decoded with soundfile
and linearly resampled to 16 kHz. Explicit `device="cpu"`/`device=-1` guarantees
zero VRAM use (verified: nvidia-smi unchanged during TTS/STT).

### Prompt enhancer
`/media/prompt` loads the `prompt-enhancer` llama model (Qwen2.5-0.5B
abliterated), sends a few-shot system prompt, and parses `{positive, negative}`
JSON from the reply (falling back to the original prompt), returning a seed.

## 10. Tool calling and web access

Enabled per request with `"tools": true` on `/chat` (CLI `--web`, UI checkbox).
`run_tool_loop` posts OpenAI-style tool schemas to the model's llama-server,
executes returned calls, appends `role: tool` messages, and repeats up to
`max_rounds` (3); after that a final no-tools completion produces the answer.
The response carries a `tool_calls` trace `[{name, arguments, result}]`.
Tool turns are non-streaming. Malformed arguments, unknown tools, and provider
failures become `error: …` tool strings - never a 500. Leaked `<tool_call>`
markup is stripped from the final content.

Tools: `web_search(query)` and `fetch_url(url)`.

### Search providers (`web.py`)
- `DuckDuckGoSearch`: html/lite endpoints, parsed with stdlib HTMLParser.
  (Blocked from Node B's IP: HTTP 202 challenge; kept as last resort.)
- `SearxNgSearch`: `GET {base_url}/search?q=…&format=json` (local container).
- `TavilySearch`: `POST https://api.tavily.com/search` with an API key.
- `FallbackSearch`: tries providers in order, first non-empty result wins,
  raises `all search backends failed` otherwise.
- `make_search_provider`: `provider: auto` chains SearxNG → Tavily → DDG
  according to what is configured; explicit `duckduckgo|searxng|tavily` names
  force one backend.

### Fetch guard (`fetch_url`)
Only `http(s)` URLs without credentials; every host resolves through
`getaddrinfo` and all addresses must be public (no loopback/private/link-local/
multicast/reserved/unspecified). Redirects are followed manually (max 5) with
the same check on every hop. Only text content types are read, responses are
capped at `max_fetch_bytes`, HTML is reduced to text (script/style dropped), and
results are truncated again before reaching the model. DNS-rebinding TOCTOU is
an accepted residual risk.

## 11. State

SQLite at `{data_dir}/state.db` (`~/.xnch/data/llm-stack/`):

| Table | Contents |
|---|---|
| `meta` | key/value (e.g. `active_stack`) |
| `model_status` | name PK, state, pid, port, ctx, started_at, last_used |
| `events` | id, ts, kind, model, detail (JSON) |
| `sessions` / `messages` | chat sessions and their messages |

Artifacts: `media/` (PNG/MP4), `audio/` (WAV), `logs/` (llama-server logs),
`searxng/` (container config). They are served by the daemon at
`/media/files/{name}` and `/audio/files/{name}` (filename traversal rejected).

## 12. REST API

FastAPI on `127.0.0.1:8765`; optional basic auth for all routes except `/health`.

| Method & path | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /status` | active stack, VRAM actual, per-model estimate/state |
| `GET /stacks` | stack definitions + active id |
| `POST /stacks/{id}/activate?force=` | activate a stack |
| `POST /stacks/deactivate` | stop GPU models (CPU models stay) |
| `GET /models` | registry summary |
| `POST /models/{name}/load` · `/unload` | single-model lifecycle |
| `POST /chat` | `{messages, model?, ctx?, session_id?, stream?, use_rag?, rag_k?, tools?}` |
| `POST /security` | `{query, code?, auto_load?}` |
| `POST /webui` | `{prompt, framework, component, auto_load?}` |
| `POST /media/image` · `/media/video` | `{prompt, steps, model?, …params}` |
| `POST /media/prompt` | prompt enhancement → `{positive, negative, seed}` |
| `POST /media/edit` | multipart: image + prompt + steps/strength/model/… |
| `POST /media/animate` | multipart: image + prompt + steps/model/seed |
| `GET /media/files/{name}` · `/audio/files/{name}` | artifact download |
| `POST /audio/synthesize` | `{text, voice?, speed?}` → WAV |
| `POST /audio/transcribe` | multipart audio → `{text}` |
| `GET /sessions/{id}` · `GET /events?since=` | history |

Error mapping: config 400 · model not found 404 · model not loaded 409 ·
constraint 409 · port in use 409 · VRAM insufficient 507 · load/switch failure 500.

## 13. CLI

`xnch-llm serve|ui`, `stack list|status|activate N|off`, `model list|load|unload`,
`vram`, `chat "msg" [--model M] [--rag] [--web]`, `security`, `webui`,
`events`, `speak`, `transcribe`. All except `serve`/`ui` are REST clients of
`XNCH_LLM_URL` (default `http://127.0.0.1:8765`).

## 14. UI

Gradio Blocks on `127.0.0.1:7860`: **Chat** (web-access checkbox), **Security**
(question + code file + auto-load), **Media Gen** (model picker, image/video/
prompt enhance/edit/animate), **Audio** (mic/upload → transcript, text → speech),
**WebUI Dev** (code generation), **Settings** (stack table, activate/deactivate,
load/unload, status JSON).

## 15. Configuration reference

`config/settings.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `daemon.host` / `daemon.port` | 127.0.0.1 / 8765 | API bind |
| `data_dir` | `~/.xnch/data/llm-stack` | state, logs, artifacts |
| `llama_server` | path to vendored binary | llama-server executable |
| `auth.enabled/username/password` | false | optional basic auth |
| `vram_reserve_gb` | 3 | headroom kept free |
| `health_timeout_s` / `stop_timeout_s` | 180 / 10 | process timeouts |
| `reaper_interval_s` | 60 | idle-reaper period |
| `rag.base_url/k/timeout_s` | `http://127.0.0.1:8000` / 8 / 30 | ragd client |
| `web.provider` | `auto` | `auto` or a backend name |
| `web.searxng_url` | `http://127.0.0.1:8888` | local SearxNG |
| `web.tavily_api_key` | `""` | optional Tavily fallback |
| `web.max_results` | 5 | results per search |
| `web.fetch_timeout_s` / `web.max_fetch_bytes` | 15 / 2,000,000 | fetch limits |

`config/models.yaml` per-model fields: `kind`, `path`, `mmproj`, `hf_id`,
`base_hf_id`, `transformer_subfolder`, `port`, `max_ctx`, `default_ctx`, `ngl`,
`weight_mb`, `kv_mb_per_token`, `extra_args`. Validation: unique names and
ports, stack references exist, stack ctx ≤ model `max_ctx`, mutex members
exist, diffusers models have no port.

## 16. Deployment and operations

- Deploy code: `rsync` the repo (excluding `.venv`, `vendor`, `models`) and
  `sudo systemctl restart xnch-llmd`.
- Weights: GGUF/GGUF-family weights live under `models/`; diffusers weights in
  the shared HF cache (`~/.cache/huggingface`). `scripts/download_models.sh` and
  `hf download` fetch them; `config/models.yaml` holds the paths/ids.
- llama.cpp is built inside the project (`vendor/llama.cpp/build/bin/llama-server`,
  CUDA). Other checkouts in `~` belong to other projects and must not be touched.
- SearxNG: `docker start|stop|logs xnch-searxng`; config in
  `~/.xnch/data/llm-stack/searxng/settings.yml` (JSON format enabled).
- Logs: `journalctl -u xnch-llmd -f`, `xnch-llm events`, per-model log files.

## 17. Security posture

- The daemon binds to loopback only; no auth by default (SSH tunnel is the trust
  boundary). Basic auth can be enabled in settings.
- The daemon only ever signals processes it spawned; foreign GPU processes are
  never touched.
- Web-fetched content is untrusted: SSRF guard on every hop, text-only, size
  capped, truncated before entering the model context.
- Artifact serving rejects path traversal; uploads are validated (image
  verification for edit/animate).
- Models have no autonomous internet access: web tools run only when the request
  opts in, and tool results are plain text.

## 18. Testing and quality gates

- `pytest` with `asyncio_mode=auto`; fakes for llama-server, VRAM provider, media
  and audio workers, RAG, and search (no GPU or network needed).
- Gates: `.venv/bin/ruff check .`, `.venv/bin/mypy src/` (strict),
  `.venv/bin/pytest` (currently 113 tests).

## 19. Known limitations

- The VRAM guard runs at load time, not during generation (no GPU lease).
- `/media/video` with Wan2.1-14B is untested (weights not downloaded).
- Whisper-tiny is small, has no VAD, and resamples linearly (>30 s audio is
  effectively truncated).
- Tool turns are non-streaming; tool-calling quality varies by model.
- DuckDuckGo scraping is blocked from Node B's IP (SearxNG is the working backend).
- No Gradio auth for the UI; keep it behind the SSH tunnel.
