# Review note: branch `Enhance` (2026-12-01)

For the reviewer of `Enhance` before it is merged into `main`. It lists what changed since the v2
submission lock (`d32caa6`, the current `main`), and the command that checks each claim. Every
command runs offline; none calls a paid API. Old results are kept beside the new ones and labelled
with their date and setup.

## 1. What changed, by commit

| Commit | Change |
|---|---|
| `0c9c857` | Answer balance seeded per run (so a small run no longer always gets the same answer), raised profile limits with a clear check at load time, and generation that skips a failing candidate instead of crashing |
| `01a1230` | Two new plugins. `meterboard`: analogue dials, 7-segment LCDs and LED bars with W / kW / MW units, new family `P6_BYPASS`. `pcb`: the tangle drawn as copper traces. Kernel display reader (segments, bar cells), faults M15 / M16, golden set 66 → 102 bundles |
| `11a5bad`, `13a72c5` | Dec 1 test report: fault matrix on fresh seeds, certification rate, Claude model test on six domains |
| `a5522ed` | Counterfactual twins fixed for `meterboard` and `pcb` datasets |
| `f665510` | `ERIC.md`, the step-by-step user guide |
| this commit | The UI and Arena take all six domains, the Dec 1 results in the Model Arena, Working Set twins, docs |

## 2. This commit in detail

**Model Arena.** Blocks, campaign files (`knot arena-run`) and `knot bench-throughput` accept
`meterboard` and `pcb`, with their own time estimates (measured Dec 1: 12 s and 8 s per item). A
new read-only view, *Claude Test · Dec 1*, shows the committed results from
`model_tests/runs/2026-11-30/summary.json` beside the Nov 27 *Showcase* audit. It reads files only,
calls nothing, and disappears if the summary is missing. The page says not to compare across the
two views.

**Studio.** Meter board and PCB in the plugin picker with proper names, OOD holdout examples
(`meters=4`, `strands=11:12`), and difficulty read-outs that describe their scenes (for example
"4 meters of 2 kinds, 3 units"). The dials an item was made with are now stored in its Working Set
row.

**Forensics.** *Generate counterfactual twins* built 0 usable twins for every Working Set item
(also on `main`): Studio items have no freshness receipt, so their scenes could not be re-sampled.
They now re-sample from the seed and dials in their Working Set row, checked against the bundle's
`scene_id`. PCB palette-swap and perceptual-clean twins were quarantined (purple traces on a green
board); they now swap tinned and gold finishes and move to the next board colour, and certify.

**Pipeline fixes found while testing.** OOD holdouts crashed on `meterboard` and `pcb`
(`KeyError`); a meter-board holdout that leaves a single instrument kind would also crash. Both
fixed.

**Labels everywhere.** One `domain_label()` gives every page the same names ("Meter board",
"PCB", "Rack patch-bay").

**Starter Working Set.** Rebuilt with one certified item per domain (6, was 4), 1.37 MB.

**No gate, threshold or tolerance was changed.** Tests that hard-coded the old counts (4 starter
items, the old Showcase button label) were updated to the new counts.

## 3. How to check each claim

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check .
uv run lint-imports && uv run mypy
uv run pytest -n 4 -q                                   # the whole offline suite
uv run pytest -q tests/arena/test_six_domains.py        # Arena domains, timing, mock campaign, Claude panel numbers
uv run pytest -q tests/pipeline/test_studio_twins.py    # holdouts, difficulty, PCB twins, Working Set twins
uv run pytest -q tests/apps/test_six_domain_pages.py    # pages under Streamlit AppTest
uv run knot selftest                                    # 102 / 102 golden bundles (about 9 min)
uv run streamlit run apps/inspector.py                  # look at the pages yourself
```

| Claim | Where it is checked |
|---|---|
| Every plugin is an Arena domain with a label and a time | `test_every_plugin_is_an_arena_domain_with_a_label_and_a_time` |
| A mock campaign runs `meterboard` and `pcb` blocks end to end | `test_mock_campaign_runs_meterboard_and_pcb_blocks_end_to_end` |
| The Claude panel shows 76 / 52 / 42 of 96 and six domains | `test_claude_test_panel_reads_the_committed_run`, `test_arena_opens_the_claude_test_beside_the_audit` |
| Holdouts work for both new plugins, including a single-kind meter board | `test_new_plugin_holdouts_resolve_and_sample`, `test_single_kind_meter_board_holdout_does_not_force_a_mix` |
| Studio items re-sample exactly, and every starter domain gets certified twins | `test_studio_scene_rebuilds_every_starter_item_exactly`, `test_every_starter_domain_gets_certified_twins` |
| Studio certifies a Meter board and a PCB item from the page | `test_studio_offers_and_certifies_the_new_plugins` |

## 4. Results: old and new, side by side

| Run | Date | Setup | Headline | File |
|---|---|---|---|---|
| v1 Phase 5 live audit | before the v2 lock | 3 domains, 1,069 trials, $1.12 | GPT-5.4 25.2 %, Gemini 2.5 Flash 20.5 %, Qwen3-VL 20.2 % | `samples/live_run/` |
| v2 live audit | 2026-11-27 | 4 domains, 59 items, *k* = 3, *T* = 0.7, 531 calls, $0.67 | GPT-5.4 44.6 %, Gemini 2.5 Flash 28.4 %, Qwen3-VL 26.6 % | `docs/evidence/v2_live_audit/` |
| Claude model test | 2026-12-01 | 6 domains, 96 fresh items, each asked twice | Opus 5.5 79.2 %, Sonnet 5.5 54.2 %, Haiku 5.5 43.8 % (first try) | `model_tests/test_2026-12-01_0140IST.md` |
| Fault matrix | v2 lock / 2026-12-01 | 14 classes × 4 injections / 16 classes × 4 injections × 4 fresh seeds | 56 / 56, then 256 / 256 caught | `VERIFICATION.md` |
| Golden self test | v2 lock / 2026-12-01 | seed 1234 | 66 / 66, then 102 / 102 | `knot selftest` |

The three model runs differ in items, models, domains and settings. Compare models within a run,
not across runs.

## 5. Not done, and why

- **Visual pass of the pages.** The pages were checked under Streamlit `AppTest` (they render, the
  controls work, the numbers are right), not in a real browser: the build machine cannot download
  one. Swarit is recording the demo video on his laptop on Dec 2, which doubles as the visual check.
- **Paid live run on `meterboard` and `pcb`.** Not run. It needs an API key and spends money, so it
  is the owner's call.
- **Shortcut probes and diversity scores for the new plugins.** Not run yet (`DATA_CARD.md`).
- **Merge to `main`.** Not done; waiting for the owner's go-ahead after review.

## 6. Compatibility

- **Datasets built before D-51 can't be re-benched or ablated with `Enhance` code.** The run-seeded
  answer balance (`0c9c857`) changes how a scene is re-sampled from its seed path, so the bench's
  colour ablation, twins and P5 control, the diversity scores and counterfactual twins refuse a
  pre-D-51 dataset (`scene of <id> does not reproduce from its seed path`). Regenerate it with
  `Enhance` code; `knot verify` still works on it. Details in `SPEC.md` D-51 (f).
