# Getting Started

This guide gets you from zero to a running stack, either for development on the Mac or daily use
against Node B.

## 1. Requirements

| Where | Needs |
|---|---|
| Mac (dev) | Python ≥ 3.11, no GPU required |
| Node B (runtime) | RTX 3090, 48 GB RAM, CUDA toolkit, cmake/g++ (llama.cpp build), systemd |

## 2. Local development (Mac)

```bash
cd ~/xnchSystems/llm-stack
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,ui]'
pytest                    # 76 tests, no GPU needed
ruff check . && mypy src/
```

Tests use a fake `llama-server` (`tests/fakes/llama-server`) and a fake VRAM provider, so the
whole daemon is exercisable without a GPU.

## 3. Using the deployed daemon (Node B)

The daemon runs under systemd on Node B at `127.0.0.1:8765`. From the Mac, open a tunnel:

```bash
ssh -f -N -L 8765:127.0.0.1:8765 node-b
```

Then use the CLI (`XNCH_LLM_URL` defaults to `http://127.0.0.1:8765`):

```bash
xnch-llm stack list                # all stack profiles
xnch-llm stack status              # active stack, models, VRAM
xnch-llm stack activate 1          # start Stack 1 (all-in-one)
xnch-llm vram                     # VRAM actual + estimates
xnch-llm chat "hello" --model ornith --rag
xnch-llm speak "hello from Kokoro" --voice af_heart    # TTS (CPU)
xnch-llm transcribe recording.wav                       # STT (CPU)
xnch-llm security "check this for SQL injection" --file app.py
xnch-llm webui "dark dashboard with a data table" --framework react --component dashboard
xnch-llm events                   # daemon event log
xnch-llm stack off                # stop every GPU model (CPU audio models stay)
```

The Gradio UI:

```bash
xnch-llm ui --daemon-url http://127.0.0.1:8765   # http://127.0.0.1:7860
```

UI tabs: **Chat** (streamed chat with the loaded model) · **Security** (question + optional code
file + auto-load) · **Media Gen** (Flux prompt/steps; deactivate the stack first) · **Audio**
(mic/upload → transcript; text → speech playback) · **WebUI Dev** (prompt + framework/component →
generated code) · **Settings** (stack table, activate/deactivate, load/unload, status JSON).
From the Mac, tunnel both ports: `ssh -f -N -L 7860:127.0.0.1:7860 -L 8765:127.0.0.1:8765 node-b`.

## 4. Stack profiles

| Stack | Users | Models |
|---|---|---|
| 1 all-in-one | 2 | Ornith 64K + Security 32K |
| 2 max-security | 1 | Security 128K + Ornith 32K |
| 3 reasoning | 1 | Qwen3-14B 128K |
| 4 media | 1 | Ornith 16K + Flux/Wan load-unload (Flux verified; Wan weights not downloaded) |
| 5 webui-dev | 1 | Coder-14B 128K |
| 6 agentic | 1 | Coder-14B 96K, 5 slots (main 64K + 4 agents × 8K) |
| 7 uncensored-media | 1 | CHROMA1-HD (image) / Wan2.2-TI2V-5B (video), one loaded at a time |

Only one stack is active at a time; switching is transactional and idempotent. A start is
refused when `free VRAM < estimate + 3 GB reserve` unless forced (`--force` / `?force=true`).

## 5. REST API quick reference

```bash
curl http://127.0.0.1:8765/status
curl -X POST http://127.0.0.1:8765/stacks/1/activate
curl -X POST http://127.0.0.1:8765/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"model":"ornith","use_rag":true}'
curl -X POST http://127.0.0.1:8765/audio/synthesize -H 'content-type: application/json' \
  -d '{"text":"hello","voice":"af_heart"}'
curl -X POST http://127.0.0.1:8765/audio/transcribe -F "file=@recording.wav"
curl -X POST http://127.0.0.1:8765/media/image -H 'content-type: application/json' \
  -d '{"prompt":"a red barn at dawn","steps":4}'
```

Media generation is available in the UI Media Gen tab (model dropdown, image/video toggle) or
the REST calls above. To edit or animate an existing image, upload it (or click "Use last
result") and use the Edit/Animate buttons, or:

```bash
curl -X POST http://127.0.0.1:8765/media/edit \
  -F "file=@photo.png" -F "prompt=make it night, moonlit" -F "strength=0.6" -F "steps=20"
curl -X POST http://127.0.0.1:8765/media/animate \
  -F "file=@photo.png" -F "prompt=gentle camera pan" -F "steps=8"
```

Editing is verified with FLUX.1-schnell (`model=flux-schnell`). Qwen-Image-2.1 editing and
Wan2.2 image-to-video are not supported yet: the 2.1 transformer needs a newer edit pipeline,
and Wan2.2 needs its modular pipeline API. Cached diffusers models: FLUX.1-schnell (stack 4), CHROMA1-HD and
Wan2.2-TI2V-5B (stack 7). Wan2.1 weights are not downloaded.
Image generation needs the VRAM guard satisfied: free VRAM >= 11 GB estimate + 3 GB reserve, so
deactivate running stacks first (`xnch-llm stack off`).

Audio runs on the CPU (Kokoro-82M TTS, Whisper-tiny STT) and never consumes VRAM; install
the optional extra with `pip install -e '.[audio]'`.

### Web access (tool calling)

Any loaded chat model can search the web and read pages when you opt in:

```bash
xnch-llm chat "What is the latest llama.cpp release?" --web
curl -X POST http://127.0.0.1:8765/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"latest llama.cpp release?"}],"tools":true}'
```

The UI Chat tab has a **Web access** checkbox. The daemon runs the agent loop (max 3 rounds)
with two tools: `web_search` and `fetch_url`, and returns a `tool_calls` trace next to the answer.
Tool requests are non-streaming. Configure the backend in `config/settings.yaml`:

```yaml
web:
  provider: auto            # auto | duckduckgo | searxng | tavily
  searxng_url: http://127.0.0.1:8888   # local SearxNG (docker container xnch-searxng)
  tavily_api_key: ""        # optional fallback for "auto"
  max_results: 5
```

`provider: auto` chains every configured backend in order (SearxNG → Tavily → DDG) and uses the
first that returns results. A local SearxNG runs as the docker container `xnch-searxng`
(`docker start|stop|logs xnch-searxng`, JSON API enabled, bound to 127.0.0.1:8888).

Fetched web content is untrusted: `fetch_url` refuses non-public targets (loopback, private and
link-local addresses, on every redirect hop), only reads text content, and results are truncated
before they reach the model.

Full endpoint list: `docs/superpowers/specs/2026-12-08-llm-stack-orchestrator-design.md` §10.

## 6. Configuration

| File | Purpose |
|---|---|
| `config/models.yaml` | Model registry: GGUF paths, ports, context limits, KV math |
| `config/stacks/stack1.yaml … stack6.yaml` | Stack profiles (models, contexts, residency, idle timeouts) |
| `config/constraints.yaml` | Mutex pairs, max concurrent generative models |
| `config/settings.yaml` | Daemon host/port, data dir, llama-server path, auth, reserve, timeouts, ragd URL |

The deployed Node B config already points at the real GGUF paths under
`/home/x-nch/llm-stack/models` and the CUDA `llama-server` binary under
`vendor/llama.cpp/build/bin/`.

State and logs live in `~/.xnch/data/llm-stack/` (`state.db`, `logs/`, `media/`).

## 7. Redeploying

```bash
rsync -a --exclude .venv --exclude vendor --exclude models ./ node-b:/home/x-nch/llm-stack/
ssh node-b 'sudo systemctl restart xnch-llmd'
```

Model weights stay on Node B (never synced from the Mac). Download new GGUFs with
`scripts/download_models.sh` on Node B, then update `config/models.yaml`.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `port already in use` | Another process owns the port; the daemon refuses to kill it. Check `ss -ltnp` on Node B. |
| `vram insufficient` | Unload other models/stacks, lower context, or force after checking `xnch-llm vram`. |
| `model failed health check` | Read the model log tail in the error, or `~/.xnch/data/llm-stack/logs/<model>.log`. |
| `/media/*` returns 501 | The diffusers worker isn't active (torch/diffusers missing). |
| `/media/*` returns 507 | Not enough free VRAM: deactivate the active stack first (`xnch-llm stack off`), see `xnch-llm vram`. |
| `/audio/*` returns 501 | The audio worker isn't active: `pip install -e '.[audio]'` in the daemon's venv and restart xnch-llmd. |
| RAG warning | ragd is down or unreachable; the chat still answers without context. |
| UI can't reach daemon | The SSH tunnel isn't up, or `--daemon-url` points at the wrong port. |
