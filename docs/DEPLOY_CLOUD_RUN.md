# Deploying the Studio as a Cloud Run sandbox

One container image serves two deployments. The switch is `KNOTWORK_PUBLIC_DEMO`.

**Live deployment:** [https://knotwork-demo-y5i4boaq7q-el.a.run.app/](https://knotwork-demo-y5i4boaq7q-el.a.run.app/) runs in locked Offline-Mock demo mode (`KNOTWORK_PUBLIC_DEMO=1`, `KNOTWORK_NETWORK=deny`, `max-instances=2`, GCP budget alert configured).

| | Self-hosted Docker (default) | Cloud Run sandbox |
|---|---|---|
| Switch | `KNOTWORK_PUBLIC_DEMO` unset or `0` | `KNOTWORK_PUBLIC_DEMO=1` |
| Storage | any folder you mount | `/tmp/knotwork_demo/` only (in-memory, lost on restart) |
| Scale | up to 100,000 items per block | 10 items per block, 3 blocks, *k* ≤ 3, 10-item Studio batches |
| Model Arena | Offline Mock or Live (OpenRouter) | Offline Mock only: no Live mode, no API key field |
| API keys | `.env`, `-e OPENROUTER_API_KEY`, or pasted for one session | never read, never accepted |
| `campaign.yaml` import | available | hidden |
| Plugins | built-ins plus `knotwork.plugins` entry points from installed wheels | the 4 built-in plugins only |
| Network | `KNOTWORK_NETWORK=deny`; live runs are an explicit opt-in | the same |

## What the sandbox enforces

`knotwork.studio.demo_guard` is active only when `KNOTWORK_PUBLIC_DEMO` is exactly `1`. When active:

- Every folder a visitor can type (Studio batch output, Arena `data_dir` / `results_dir` / register
  folder, Export output) is resolved, with symlinks and `..` expanded, and refused unless it lies
  inside `/tmp/knotwork_demo/`.
- Studio batch size, items per block, block count, repeats and spend are capped server-side. The
  caps hold whatever the UI submits.
- Model Arena runs **Offline Mock only**. The `Live (OpenRouter)` mode and every API key field are
  removed from the page, and the launch handler (`knotwork.arena.planning.start`) forces
  `mode="mock"` with no key whatever the request says. Resuming a live session is refused. The
  server's `OPENROUTER_API_KEY` and `.env` are never read.
- The `Import campaign.yaml` uploader is hidden.
- External plugins are not loaded: the registry skips the `knotwork.plugins` entry-point scan, so
  only `tangle`, `gauge`, `panel` and `rack_patch` run.
- A sandbox banner is shown on all five pages: "Live Interactive Sandbox (Offline Mock only ·
  capped at 10 items/block · ephemeral /tmp storage)".

With the variable unset or `0`, the guard changes nothing. `tests/apps/test_demo_guard.py` covers
confinement, traversal, caps, key isolation, the Offline-Mock-only lock (UI and server side), the
hidden campaign import, the skipped entry-point scan and the no-op case.

The sandbox is for demonstrating the system. Run real campaigns locally or in self-hosted Docker.

## 1. Deploy

From the repository root, with the `gcloud` CLI signed in and a project selected.

Bash:

```bash
gcloud run deploy knotwork-demo \
  --source . \
  --region asia-south1 \
  --memory=2Gi --cpu=2 \
  --timeout=3600 \
  --session-affinity \
  --min-instances=0 --max-instances=2 \
  --set-env-vars KNOTWORK_PUBLIC_DEMO=1,KNOTWORK_NETWORK=deny \
  --allow-unauthenticated
```

PowerShell (backtick continues a line; the comma-separated value must be quoted):

```powershell
gcloud run deploy knotwork-demo `
  --source . `
  --region asia-south1 `
  --memory=2Gi --cpu=2 `
  --timeout=3600 `
  --session-affinity `
  --min-instances=0 --max-instances=2 `
  --set-env-vars "KNOTWORK_PUBLIC_DEMO=1,KNOTWORK_NETWORK=deny" `
  --allow-unauthenticated
```

`--source .` builds the repository `Dockerfile` with Cloud Build. Cloud Run sets `PORT`, and the
image's default command serves the Studio on `${PORT:-8501}`. Streamlit holds one WebSocket per
visitor, so the long `--timeout` and `--session-affinity` keep a session on one instance.

To build and push the image yourself (replace `PROJECT_ID`):

```bash
docker build -t asia-south1-docker.pkg.dev/PROJECT_ID/knotwork/knotwork:v2 .
docker push asia-south1-docker.pkg.dev/PROJECT_ID/knotwork/knotwork:v2
gcloud run deploy knotwork-demo --image asia-south1-docker.pkg.dev/PROJECT_ID/knotwork/knotwork:v2 \
  --region asia-south1 --memory=2Gi --cpu=2 --timeout=3600 --session-affinity \
  --min-instances=0 --max-instances=2 \
  --set-env-vars KNOTWORK_PUBLIC_DEMO=1,KNOTWORK_NETWORK=deny --allow-unauthenticated
```

Do not pass `OPENROUTER_API_KEY` to the service unless you also turn on Live Demo Runs
(section 2b); otherwise the sandbox ignores it.

## 2. Smoke check

Bash:

```bash
URL=$(gcloud run services describe knotwork-demo --region asia-south1 --format 'value(status.url)')
curl -fsS "$URL/_stcore/health"          # prints "ok"
```

PowerShell:

```powershell
$URL = gcloud run services describe knotwork-demo --region asia-south1 --format "value(status.url)"
Invoke-RestMethod "$URL/_stcore/health"   # prints "ok"
```

Then open the URL in a browser and check four things:

1. The sandbox banner shows on all five pages.
2. Studio: a 10-item batch builds, and sample count, batch size and repeats stop at their caps.
3. Model Arena: the default Offline Mock campaign launches and finishes. A results folder outside
   `/tmp/knotwork_demo/` is refused with a message.
4. Model Arena offers only Offline Mock: no Live mode, no API key field and no
   `Import campaign.yaml` uploader.

The same check runs locally against the image:

```bash
docker run --rm -p 8080:8080 -e PORT=8080 -e KNOTWORK_PUBLIC_DEMO=1 knotwork:v2
```

## 2b. Optional: Live Demo Runs on a capped server key (finale demo)

`KNOTWORK_DEMO_SERVER_LIVE=1` (together with `KNOTWORK_PUBLIC_DEMO=1`) lets anyone on the page run
a small live campaign on **our** OpenRouter key, with no key field anywhere. Every other sandbox
rule above still holds. What the server enforces (`demo_guard.server_live_problems`,
`live_budget.admit`, both called from `planning.start` / `planning.resume`):

| Guard | Value | Where to change it |
|---|---|---|
| Items per run | 5, in 1 block, *k* = 1 | `demo_guard.SERVER_LIVE_LIMITS` |
| Models | at most 3 per run, from `openai/gpt-5.4`, `google/gemini-3.8-flash`, `qwen/qwen3-vl-235b-a22b-instruct`, `anthropic/claude-sonnet-5.5`, `nvidia/nemotron-3.5-super-vl` (the preset picks the first three; no Opus-class model) | `demo_guard.SERVER_LIVE_MODELS` |
| Spend per run | $0.50 (the runner stops at the cap, holding each call at the dearer of its estimate and the dearest real call seen) | `demo_guard.SERVER_LIVE_LIMITS` |
| Output tokens, concurrency | at most 512 per call, at most 2 calls at once | `demo_guard.SERVER_LIVE_LIMITS` |
| AI Executive Brief | off (the Report tab gets no key; the offline statistics report still works) | `demo_guard.ai_brief_allowed` |
| Provider | OpenRouter only; the custom-endpoint mode is hidden so the key never goes elsewhere | — |
| Total budget | $20, checked before every launch against OpenRouter's own spend counter for the key (`GET /api/v1/key`, field `usage`) plus the $0.50 cap of every run admitted in the last 15 minutes (the counter does not see runs still in flight); if the counter cannot be read, the run is refused | env `KNOTWORK_DEMO_SPEND_CAP_USD` |
| Runs per hour | 3 per browser session, 12 per server instance | env `KNOTWORK_DEMO_LIVE_RUNS_PER_HOUR` (instance) |

The total budget reads OpenRouter's counter, so it covers every instance and survives restarts,
but only if the key is used for nothing else: **create a separate key for the demo**, and give
it its own credit limit on OpenRouter (Keys → the key → credit limit, for example $20) as a
second guard. The hourly run limits are kept per instance in `/tmp` and reset on restart; they
slow down abuse, the dollar budget stops it. **Deploy the live demo with `--max-instances=1`**:
each instance has its own ledger, so with 2 instances the server limit is really 24 runs per
hour and the in-flight reservations of one instance are invisible to the other. The per-session
limit of 3 follows the Streamlit session, so a page reload starts a new count; the per-instance
limit of 12 is the one that holds (it is not keyed by IP on purpose: judges on one venue network
share an address).

Store the key in Secret Manager rather than as a plain variable, so it never shows in the
service's settings page:

```bash
printf '%s' 'sk-or-v1-…' | gcloud secrets create knotwork-demo-openrouter --data-file=-
gcloud secrets add-iam-policy-binding knotwork-demo-openrouter \
  --member="serviceAccount:$(gcloud run services describe knotwork-demo --region asia-south1 \
            --format 'value(spec.template.spec.serviceAccountName)')" \
  --role=roles/secretmanager.secretAccessor
gcloud run services update knotwork-demo --region asia-south1 \
  --set-secrets OPENROUTER_API_KEY=knotwork-demo-openrouter:latest \
  --update-env-vars KNOTWORK_DEMO_SERVER_LIVE=1,KNOTWORK_DEMO_SPEND_CAP_USD=20 \
  --max-instances=1
```

If `serviceAccountName` prints nothing, the service runs as the default compute service account
(`PROJECT_NUMBER-compute@developer.gserviceaccount.com`); use that. Keep `KNOTWORK_NETWORK=deny`:
the page process still makes no network calls except the budget check, and each live runner is
allowed only `openrouter.ai`.

Smoke check after the update: open Model Arena → New Session → `Live · OpenRouter`, click
**Use the live demo preset** (5 `Rack patch-bay · Clean` items, seed 2611, the three preset
models), launch, and confirm the run finishes with real replies. Then swap in
`anthropic/claude-sonnet-5.5` and `nvidia/nemotron-3.5-super-vl` for one run and check both give
graded answers (not `format_violation` from a cut-off reply); open the Report tab and confirm the
AI Executive Brief checkbox is greyed out. To close live runs at once, set `KNOTWORK_DEMO_SERVER_LIVE=0` (or remove it) and the page is back to
Offline Mock only.

## 3. Cost and teardown

With `--min-instances=0` the service scales to zero, so an idle sandbox costs only image storage.
While in use, one instance with 2 vCPU and 2 GiB is billed per second, and `--max-instances=2`
bounds the worst case. Check current Cloud Run prices before a public event.

Set a billing budget alert before you publish the URL. `--max-instances=2` caps concurrency, not
spend over time. In the Google Cloud console open **Billing → Budgets & alerts → Create budget**,
scope it to the project, set a monthly amount (for example $10) and keep the default 50 %, 90 % and
100 % email thresholds. The same from the CLI (replace `BILLING_ACCOUNT_ID` and `PROJECT_ID`):

```bash
gcloud billing budgets create --billing-account=BILLING_ACCOUNT_ID \
  --display-name="knotwork-demo" --budget-amount=10USD \
  --filter-projects=projects/PROJECT_ID \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
```

A budget alert notifies you; it does not stop the service. Delete the service (below) to stop billing.

```bash
gcloud run services delete knotwork-demo --region asia-south1
gcloud artifacts docker images list asia-south1-docker.pkg.dev/PROJECT_ID/cloud-run-source-deploy   # then delete old images
```
