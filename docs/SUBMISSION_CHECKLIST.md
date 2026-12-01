# Submission checklist: Innodata AI Hackathon 2026, Track 2 (Visual Task Factory)

This file maps each official requirement to the artifact that meets it and the check that shows it.
Section C follows the 11-slide order of the official template; the deck uses these slide titles
verbatim and in this order. Deck copy and portal text are written at submission time and are not
committed. Gate `p6.docs` (`scripts/verify_phase.py`, D-47) parses sections C and D of this file.

## A. Required deliverables

| Requirement (official) | Knotwork artifact | Proven by |
|---|---|---|
| Runnable source code | this repo: `uv sync --locked && uv run knot selftest --seeds-only`, or the offline [`Dockerfile`](../Dockerfile) | CI (`.github/workflows/ci.yml`: `tier0` + `tier1` on every push), golden selftest in `nightly.yml` |
| Sample task packages | [`samples/twins/`](../samples/twins/) (one certified twin triple per plugin, full `task.json` certificates), [`samples/live_failures/`](../samples/live_failures/), [`samples/fault_proof/`](../samples/fault_proof/) (default `M3 → E_LABEL_MISMATCH` pair); full Harbor / HF parquet / RLVR export via `uv run knot export --format all` | gates `p4.export_harbor`, `p4.hf_rlvr` |
| Validation test logs | [`VERIFICATION.md`](../VERIFICATION.md) (gate results), [`samples/live_run/`](../samples/live_run/) (live bench report + 1,069 per-trial records: 997 main run, 72 true-premise control), [`docs/evidence/v2_live_audit/`](evidence/v2_live_audit/) (v2 four-domain live audit, Nov 27: report, metrics, 531-trial summary, post-training summary, `verification_log.txt`), [`model_tests/`](../model_tests/test_2026-12-01_0140IST.md) (Dec 1 report: fault matrix on fresh seeds, certification rate, Claude model test on six domains), CI runs on GitHub Actions | `VERIFICATION.md`, `BLOCKERS.md` |
| Technical documentation | [`README.md`](../README.md), [`SPEC.md`](../SPEC.md), [`VERIFICATION.md`](../VERIFICATION.md), [`DATA_CARD.md`](../DATA_CARD.md), [`BLOCKERS.md`](../BLOCKERS.md), [`PLUGIN_SDK.md`](PLUGIN_SDK.md), [`DEPLOY_CLOUD_RUN.md`](DEPLOY_CLOUD_RUN.md), [`docs/schemas/`](schemas/) | `tests/conformance/test_submission_alignment.py`, gate `p6.docs` (documentation checks) |
| Live prototype demo | Live sandbox [https://knotwork-demo-y5i4boaq7q-el.a.run.app/](https://knotwork-demo-y5i4boaq7q-el.a.run.app/) (locked Offline-Mock demo mode (`KNOTWORK_PUBLIC_DEMO=1`, `KNOTWORK_NETWORK=deny`, `max-instances=2`, GCP budget alert configured)); 5-page Studio (`uv run streamlit run apps/inspector.py`: Studio, Forensics, Human Eval, Export, Model Arena), `knot` CLI walk-through, `uv run knot report` (self-contained `artifacts/report/report.html`), demo video | `tests/apps/` |

## B. Template phrases answered explicitly

| Template phrase | Where it is answered | Evidence |
|---|---|---|
| "measures true reasoning performance while preventing test data leakage" | **Freshness Protocol**: beacon-seeded generation (drand / NIST / offline), SHA-256 content addressing, sealed answer commitments, API burn ledger, `KNOTWORK-CANARY-…` canary; plus shortcut probes ≤ chance + 5 % | `freshness_receipt.json`, `artifacts/phase3/probe_report.json` (one residual row: `BLOCKERS.md` 3.6) |
| "pytest or Harbor framework for evaluation" | **Native Harbor exporter** (`knot export --format harbor`) with oracle `solution/solve.sh` and `tests/test.sh` → `reward.txt`/`reward.json`; automated oracle pytest (oracle = 1.0, wrong = 0.0) | `tests/export/test_harbor_oracle.py`, gate `p4.export_harbor` |

## C. 11-slide deck mapping — official template order

| # | Official slide title | Knotwork content | Figure(s) |
|---|---|---|---|
| 1 | **Cover** — Team Name, Team Leader Name, Problem Statement | Team Bilota (Swarit Sharma, Pankaj David); problem statement: *Track 2 — Visual Task Factory: reusable synthetic visual tasks with provably valid labels* | — |
| 2 | **Brief about the Idea** | Knotwork: a proof-carrying factory. Untrusted plugins draw scenes; an import-isolated trusted kernel re-derives every answer from renderer object masks, cross-checked against the visible image via a beauty-only sanity oracle, colourblindness (CVD) gate, and stray-ink witness, and issues a certificate | `docs/assets/studio_rack_patch_vcot.png` |
| 3 | **Opportunity / Differentiation / USP** | Answer the template phrase verbatim: *"measures true reasoning performance while preventing test data leakage"* → Freshness Protocol (beacon-seeded generation, content addressing, sealed answer commitments, burn ledger, canary) + shortcut probes ≤ chance + 5 % + Vendi diversity 2.1×–3.7× vs recolour-only | fig06_diversity_vendi |
| 4 | **List of Features Offered** | 6 plugins (rack_patch, tangle, gauge, panel, meterboard, pcb), 12 question families incl. T_GASLIGHT and P6_BYPASS, causal/nuisance minimal-pair twins, M1–M16 fault matrix (64 / 64 caught, 1 / 64 clean rejected), file-only `knot verify`, Harbor / HF / RLVR exporters, 5-page Studio with Model Arena (pass@k / pass^k), grounded vCoT + DPO + GRPO post-training pack with an anti-reward-hacking verifier, `knot gate` regression gating | fig03_twin_consistency, `docs/assets/forensics_twins.png` |
| 5 | **Process Flow / Use-Case Diagram** | sample → render (2× beauty / 1× non-AA masks + id buffer) → claims → D1 / D3 certification → certified bundle or quarantine (E_*) → export / benchmark / Model Arena | — (architecture diagram in `README.md`) |
| 6 | **Wireframes / Mock Diagrams** | Studio pages (Studio, Forensics, Human Eval, Export, Model Arena), Post-Training Pack and reward sandbox, `knot` CLI, `knot report` HTML, `samples/` task packages | `docs/assets/*.png` (5 screenshots, 1440 × 900), fig05_failure_examples |
| 7 | **Architecture Diagram** | Trusted `knotcore` (TCB contract: allow-listed imports, no network / process / dynamic code, no `SceneIR.payload`, pinned `kernel_sha256`; import-linter isolation) vs untrusted plugins; data flow across the trust boundary | — (architecture diagram in `README.md`) |
| 8 | **Technologies Used** | Pure-Python wheels (Pillow, NumPy, SciPy, scikit-image, shapely, RapidOCR, pydantic v2, Streamlit, uv), Docker; answer the template phrase verbatim: *"pytest or Harbor framework for evaluation"* → native Harbor exporter (`solve.sh` oracle, `tests/test.sh` → `reward.json`) + oracle pytest (oracle = 1.0, wrong = 0.0) + HF parquet / RLVR | — |
| 9 | **Estimated Implementation Cost** | $0 core (offline, zero API keys, laptop + free CI); live 3-VLM benchmark **$1.12 actual** (943 paid calls, 1,069 trials, $5.00 cap; $0.50 cap on the control) plus the v2 four-domain live audit **$0.67 actual** (531 calls, k = 3, T = 0.7, $10.00 cap): colour-ablation collapse (GPT-5.4 59.4 → 3.1 %), twin consistency, premise control (no model detectably told true from false premises), accuracy by task | fig01_colour_ablation, fig02_false_premise, fig04_accuracy_by_task |
| 10 | **Hackathon Deliverables** | Public GitHub repo, `samples/` (twin triples, live failures, live run outputs, fault proof), `VERIFICATION.md`, technical docs (`README`, `SPEC`, `DATA_CARD`), `docs/figures/`, `docs/assets/`, `Dockerfile`, demo video | — |
| 11 | **Thank You** | Links (repo, video) + offline reproduction: `uv sync --locked && uv run knot selftest --seeds-only` or `docker run --rm knotwork uv run knot selftest --seeds-only` | — |

## D. Hack2skill portal fields

| Field | Constraint | Content |
|---|---|---|
| Challenges | select **Visual Task Factory** | — |
| Prototype Brief | ≤ 1,024 characters | summary of `README.md` (idea, proof metrics, headline finding) |
| Technology Stack | ≤ 1,024 characters | slide 8 content |
| GitHub Public Repo Link | public URL | repository URL |
| Demo Video Link | public URL | video URL |
| Solution Deck (PDF) | 11 slides, official template | built from section C + `docs/figures/` + `docs/assets/` |

## E. Final human steps (cannot be automated)

1. Done: `feat/vtf-v2` merged into `main` through PR #1 (`b92915e`); the repository is public.
2. Record the demo video (Studio tour, `knot selftest`, `knot mutate`, `knot verify`, `knot export --format harbor` + oracle test, `knot report`).
3. Fill the portal fields (section D) with the repo and video URLs.
4. Build the 11 slides in the official template from section C + `docs/figures/` + `docs/assets/`, export PDF.
