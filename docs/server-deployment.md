# WeTrain Server Deployment Guide

Minimal guidance for running `wetrain serve` outside a laptop REPL.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[server]"   # fastapi + uvicorn; also included in .[dev]
```

## Start

```bash
# Optional shared-secret auth. When set, every route except /health
# (and OpenAPI docs) requires header: X-API-Key: <value>
export WETRAIN_API_KEY="replace-me"

wetrain serve --host 0.0.0.0 --port 8000
# or: uvicorn wetrain.server.app:app --host 0.0.0.0 --port 8000
```

Health check (always public):

```bash
curl -s http://127.0.0.1:8000/health
```

## Agent-driven experiments

`POST /experiments` accepts a fixed set of built-in Agent types. For example,
the LLM advisor uses the server process's provider settings while exposing only
bounded policy options in the request:

```json
{
  "experiment_name": "llm-supervised-run",
  "goal": {"primary_metric": "loss", "direction": "min", "max_steps": 100},
  "interventions": {"max_calls": 8, "cooldown_steps": 3, "min_lr": 0.00001, "max_lr": 0.2},
  "agents": [{"type": "LLMAdvisorAgent", "trigger_every_steps": 5, "max_retries": 0}]
}
```

Configure the provider on the server with `WETRAIN_LLM_BASE_URL`,
`WETRAIN_LLM_MODEL`, and `WETRAIN_LLM_API_KEY`. For a local OpenAI-compatible
endpoint such as Ollama, set `WETRAIN_LLM_BASE_URL` to that endpoint. Do not
put credentials in experiment JSON. Unknown Agent types or configuration fields
are rejected with HTTP 422. Synchronous step observation
and Agent calls run in worker threads under a per-experiment lock, so a slow
LLM request does not block health checks or unrelated experiments.

## Auth

Set `WETRAIN_API_KEY` to require a shared secret:

- HTTP routes (except `/health`, `/docs`, `/openapi.json`, `/redoc`) need header `X-API-Key`
- WebSocket `/ws/experiments/{name}` needs the same secret via query `?api_key=...` or header `X-API-Key`

Custom REST Agents must be registered by trusted Python code in the server
process with `wetrain.server.register_agent_factory` before accepting requests.
The registration declares every JSON field clients may supply; requests cannot
provide import paths or Python source. Run the server from a trusted bootstrap
module when custom registrations are needed, and treat those factories as
ordinary in-process application code rather than sandboxed plugins.

```bash
curl -s -X POST http://127.0.0.1:8000/experiments \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-me" \
  -d '{"experiment_name":"demo","goal":{"primary_metric":"loss","direction":"min","max_steps":10}}'
```

WebSocket timeline:

```text
ws://127.0.0.1:8000/ws/experiments/{experiment_name}?api_key=replace-me
```

## Production notes

| Topic | Current state | Recommendation |
| --- | --- | --- |
| Auth | Optional `WETRAIN_API_KEY` | Always set behind any network boundary |
| Process model | Single uvicorn worker, in-memory experiment store | One process per host; do not scale workers yet |
| Training routes | `/spec/run` and `/autotrain` use one serialized worker-thread slot per process; Bridge operations use a per-experiment worker lock | Health and unrelated experiments remain responsive; operations within one experiment execute serially |
| Persistence | Experiments live in process memory | Use Bridge/artifacts on disk for durable runs |
| TLS / reverse proxy | Not built-in | Terminate TLS at nginx/caddy/cloud LB |
| Multi-GPU training via API | Not production-ready | Keep heavy training in-process / TorchExperiment |

## Process supervision (example)

`systemd` unit sketch:

```ini
[Unit]
Description=WeTrain Server
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/wetrain
Environment=WETRAIN_API_KEY=replace-me
ExecStart=/opt/wetrain/.venv/bin/wetrain serve --host 127.0.0.1 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Prefer binding to localhost and putting a reverse proxy in front when exposing outside the machine.
