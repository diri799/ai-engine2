# Deployment

The AI engine runs as a Docker web service on Render.

## Live service

| | |
|---|---|
| URL | https://ai-engine2.onrender.com |
| Service | `ai-engine2` (`srv-dbi1dg6i0phs73ciik5g`) |
| Repo / branch | `diri799/ai-engine2`, `main` |
| Runtime | Docker, from `./Dockerfile` |
| Plan / region | free / Frankfurt |
| Health check | `GET /health` (unauthenticated) |
| Auto-deploy | on push to `main` |

The dashboard service is named `ai-engine2`; the `render.yaml` blueprint in this
repo declares `forex-ai-engine` and has not been applied to it. Configuring the
service by hand (env vars below) is what is currently in effect.

Last verified 2026-10-30: deploy `dep-dbi1i4a9lscs73fdt0og` `live` on commit
`030efe6`, `/health` returning `200 {"status":"ok","activeModel":null}`, and
`/internal/models` returning `401` without a token.

## Cold starts (free plan)

The free plan has 512 MB RAM, 0.1 CPU and **no always-on instance**: Render
suspends the service after ~15 minutes without traffic and the next request
pays a **30–60 s cold start**.

That interacts badly with the backend's defaults:

- `AI_ENGINE_TIMEOUT_MS=20000` is shorter than a cold start, so the first
  analysis after an idle period fails with a timeout even though the engine is
  healthy. Point the backend at this URL and raise the timeout (e.g. `90000`):

  ```dotenv
  AI_ENGINE_URL=https://ai-engine2.onrender.com
  AI_ENGINE_TIMEOUT_MS=90000
  AI_ENGINE_SERVICE_TOKEN=<same value as SERVICE_TOKEN on Render>
  ```

- Render restarts when a health check fails, and the image's `HEALTHCHECK` has
  `--start-period=20s`. A cold start slower than that budget shows as an
  unhealthy instance rather than a slow one; the interval/retries in the
  `Dockerfile` tolerate roughly a minute.
- There is no persistent disk. `ARTIFACT_DIR=artifacts` lives inside the
  container, the `.dockerignore` excludes generated artifacts, and every deploy
  or restart starts with an empty directory — `activeModel` is therefore always
  `null` until a model is trained/activated at runtime, and any activation is
  lost on the next restart. Promotion stays fail-closed by design; do not
  promote a model just to make this endpoint return a probability.

Keep the service warm with an external pinger hitting `/health` every few
minutes if cold-start latency is unacceptable. That does not fix ephemeral
storage.

## Independent learning store (ephemeral)

The independent trader keeps its verified outcomes, executed trades and derived
policy under `ARTIFACT_DIR/independent/`. It is service-token protected:

| Endpoint | Purpose |
|---|---|
| `POST /independent/learn` | Ingest verified outcomes and closed journal trades (max 5000 outcomes per call); idempotent by `predictionId` and by trade `tradeId`/`fingerprint` |
| `GET /independent/learning` | Current report: outcome summary, executed-trade summary, insights, adaptations, policy version, `outcomeCount` and `executedCount` |

The store is computed only from outcomes that arrived with evidence, and the
policy can only withhold pairs/regimes or raise floors — it never flips
thresholds randomly and never promotes a model. Prediction outcomes and journal
trades are separate evidence sources: trades are stored in `executed.json`,
counted as `executedCount`, and can withhold a pair or regime but never lift a
block or alter a prediction outcome. Both sources use the same monotonic,
fail-closed policy.

`ARTIFACT_DIR` is not durable on the free plan. A restart starts with an empty
store: `GET /independent/learning` reports `outcomeCount: 0`,
`executedCount: 0` and `policy: policy-default` until the backend re-sends its
verified history. The backend detects this by comparing counts and re-posts both
the verified outcomes and the closed trades (idempotent by design), so the
recovery is automatic; it does not need a persistent disk to be safe.

## Environment variables

Set in the Render dashboard, never committed:

| Key | Value |
|---|---|
| `ENV` | `production` |
| `LOG_LEVEL` | `info` |
| `ARTIFACT_DIR` | `artifacts` |
| `SERVICE_TOKEN` | random secret; must equal the backend's `AI_ENGINE_SERVICE_TOKEN` |
| `MAX_CANDLES_PER_TIMEFRAME` | `5000` |
| `MAX_REQUEST_BYTES` | `4000000` |
| `DATA_STALE_AFTER_MINUTES` | `90` |

Do not set `AI_ENGINE_HOST`/`AI_ENGINE_PORT` on Render. The container binds
`0.0.0.0` and the port Render injects as `$PORT`:

```dockerfile
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

## Deploying

1. Push to `main`; auto-deploy builds the Docker image and releases it once
   `/health` passes.
2. Or open the service in the Render dashboard → **Manual Deploy** → *Deploy
   latest commit*.
3. Render API (key read from the environment, never echoed):

   ```bash
   curl -sS -H "Authorization: Bearer $RENDER_API_KEY" \
     "https://api.render.com/v1/services/srv-dbi1dg6i0phs73ciik5g/deploys?limit=5"
   ```

## Verifying a deploy

```bash
curl -sS -m 120 https://ai-engine2.onrender.com/health
# {"status":"ok","service":"forex-ai-engine","version":"0.1.0","activeModel":null,"uptimeSeconds":...}

curl -sS -o /dev/null -w '%{http_code}\n' https://ai-engine2.onrender.com/internal/models
# 401 — service-token guard is active
```

A deploy counts as successful only when Render reports the deploy as `live`
**and** `/health` answers `200`. A green build alone is not enough.
