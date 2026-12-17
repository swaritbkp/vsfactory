# ERIC: the Knotwork user guide

**ERIC** stands for **E**asy to **R**emember **I**f **C**onsulted. It is also the order you use
Knotwork in, every time:

> **E**quip the bench → **R**ender the puzzles → **I**nspect the proof → **C**onsume the data.

If you remember only one line from this guide, remember that one. Every chapter below is one of
those four letters, and every step inside a chapter has the same three parts:

- **Do:** the exact command or click.
- **See:** what you should get back, copied from a real run.
- **Fix:** what to do when you get something else.

All the outputs in this guide come from a real run on the `Enhance` branch on 1 December 2026.
Your bundle ids and timings will differ, but the shape of every output will match.

---

## The ERIC card

Print this, or keep it open in a tab. It is the whole guide on one screen.

| Step | One command | You should see | Stop if |
|---|---|---|---|
| **E**quip | `uv sync --locked && uv run knot selftest --seeds-only` | the self test passes, `knot plugins` lists 6 plugins with status `ok` | any plugin is not `ok` |
| **R**ender | `uv run knot generate --plugin meterboard --n 4 --seed 7 --twins --out data/meters` | `generate: meterboard 4 base items, 12 bundles, fq=0.000` | `fq` is above 0 or bundles are missing |
| **I**nspect | `uv run knot verify data/meters` | `verify: 12/12 bundles ok` | any bundle fails: read `verify_report.json` |
| **C**onsume | `uv run knot export --format all --data data/meters --out export/meters` | a `harbor/`, `hf/`, `rlvr/` folder and `dataset_manifest.json` | the export count is lower than the bundle count |

Three rules hold everywhere:

1. **Offline by default.** Nothing in this guide calls the internet or spends money. Only `--live`
   and "Live" modes do, and they stop to ask first.
2. **Only certified data leaves.** A puzzle is kept only when the kernel, re-reading the pixels,
   gets the same answer the generator intended. Everything else goes to quarantine.
3. **Every rejection has a code.** If something is quarantined, its `E_...` code tells you exactly
   why. [Appendix C](#appendix-c-error-codes-in-plain-english) explains each one.

---

## Contents

- [What Knotwork is, in one minute](#what-knotwork-is-in-one-minute)
- [E: Equip](#e-equip) (install, check, learn the plugins)
- [R: Render](#r-render) (make certified puzzles in the Studio or on the command line)
- [I: Inspect](#i-inspect) (verify, read a certificate, quarantine, fault matrix, probes)
- [C: Consume](#c-consume) (export, benchmark, find why a model fails, gate, post-training)
- [Recipes: five jobs from start to finish](#recipes-five-jobs-from-start-to-finish)
- [Appendix A: puzzle types and question families](#appendix-a-puzzle-types-and-question-families)
- [Appendix B: what is inside a dataset folder](#appendix-b-what-is-inside-a-dataset-folder)
- [Appendix C: error codes in plain English](#appendix-c-error-codes-in-plain-english)
- [Appendix D: the fault matrix, M1 to M16](#appendix-d-the-fault-matrix-m1-to-m16)
- [Appendix E: glossary](#appendix-e-glossary)
- [Appendix F: troubleshooting](#appendix-f-troubleshooting)
- [Appendix G: safety and spending](#appendix-g-safety-and-spending)
- [Appendix H: every command on one page](#appendix-h-every-command-on-one-page)

---

## What Knotwork is, in one minute

Knotwork is a factory for **visual puzzles with proven answers**. It draws a picture (cables
through a tangle, a gauge, a control panel of meters, a PCB, a rack patch bay), asks a question
about it, and stores the answer.

The part that makes it different is the **kernel**, `knotcore`. Before a puzzle is kept, the kernel
looks at the rendered pixels, works the answer out again on its own, and writes a **certificate**.
The generator's answer is called **D1**. The kernel's answer is called **D3**. A puzzle is released
only when **D1 = D3**.

Here is a real certified puzzle from the meterboard plugin:

- **Question:** "Follow the cable from feeder N to the meter it is plugged into. What does that
  meter read, in the unit printed beside it?"
- **Answer (D1):** `67`
- **Kernel's reading (D3):** `67.0387`, with a tolerance of `0.943`
- **The kernel's reasoning steps:**
  1. `TRACE` from `meterboard/terminal:start_N` → reaches end `M2`
  2. `GAUGE_OF` `M2` → `meterboard/gauge:g2`
  3. `READ` `meterboard/gauge:g2` → `67.0387 ± 0.943`
- **Verdict:** `CERTIFIED`, 9 claims checked, 0 failed, 64 checks passed.

Each puzzle is saved as a **bundle**: the picture, the question, the answer, one mask per object
and the certificate. A folder of bundles is a **dataset**.

---

## E: Equip

*Get the bench ready and prove it works before you make anything.*

### E1. Install

**Do** (from the repository root):

```bash
uv sync --locked
```

**See:** uv creates `.venv/` and installs the exact versions in `uv.lock`, then reports how many
packages it resolved and installed. It ends without an error.

**Fix:**
- `uv: command not found`: install uv first (see the uv website), then run the line again.
- Python version errors: Knotwork needs Python 3.11 or 3.12.
- Prefer a container? See [E4](#e4-optional-run-everything-in-docker).

### E2. Prove the bench works

**Do:**

```bash
uv run knot selftest --seeds-only    # about a second: the seed known-answer test
uv run knot selftest                 # about 9 minutes on one machine: the golden bundles
```

**See:** the seed test prints one line of JSON that starts with `{"ok": true, "vector": {...`.
The full self test regenerates the committed golden bundles for all six plugins byte for byte and
re-verifies them. It ends with `verify: 102/102 bundles ok`. Both finish with exit code 0.

**Fix:** if the seed test fails, your environment is not the locked one. Run `uv sync --locked`
again and make sure you are using `uv run`, not a system `python`.

### E3. Meet the six plugins

**Do:**

```bash
uv run knot plugins
```

**See:**

```
+------------+---------+---------+--------+-----------------------------+--------+
| name       | source  | version | status | origin                      | detail |
+------------+---------+---------+--------+-----------------------------+--------+
| tangle     | builtin | 1.0.0   | ok     | knotwork.plugins.tangle     |        |
| gauge      | builtin | 1.0.0   | ok     | knotwork.plugins.gauge      |        |
| panel      | builtin | 1.0.0   | ok     | knotwork.plugins.panel      |        |
| meterboard | local   | 1.0.0   | ok     | knotwork.plugins.meterboard |        |
| pcb        | local   | 1.0.0   | ok     | knotwork.plugins.pcb        |        |
| rack_patch | builtin | 1.0.0   | ok     | knotwork.plugins.rack_patch |        |
+------------+---------+---------+--------+-----------------------------+--------+
```

| Plugin | What it draws | Its question families |
|---|---|---|
| `tangle` | coloured cables crossing over and under each other | T1 trace, T2 cross, T3 on top |
| `gauge` | one analogue dial with coloured zones | G1 read, G2 zone |
| `panel` | sockets wired through a tangle to several gauges | P1–P5 and T_GASLIGHT |
| `meterboard` | feeders wired to analogue dials, 7-segment LCDs and LED bars | P1 read, P3 biggest, P6 bypass |
| `pcb` | copper traces and vias on a circuit board | T1 trace, T2 cross, T3 on top |
| `rack_patch` | a server-rack patch bay with labelled ports | T1 trace, T2 cross |

[Appendix A](#appendix-a-puzzle-types-and-question-families) says what each family asks.

**Fix:** a plugin whose status is not `ok` has a `detail` column saying why. External plugins you
installed yourself appear here too; see `docs/PLUGIN_SDK.md`.

### E4. Optional: run everything in Docker

**Do:**

```bash
docker build -t knotwork:v2 .
docker run --rm knotwork:v2 uv run knot selftest --seeds-only   # check, then exit
docker run --rm -p 8501:8501 knotwork:v2                        # the Studio at http://localhost:8501
```

**See:** the image runs with `KNOTWORK_NETWORK=deny` and no API keys, so nothing inside it can
reach the internet.

**Fix:** port 8501 busy? Use `-p 8600:8501` and open `http://localhost:8600`.

> **Remember E:** *sync, selftest, plugins.* If those three pass, the bench is ready.

---

## R: Render

*Make certified puzzles.* You can do this two ways. The **Studio** is best for looking at single
puzzles and learning. The **command line** is best for datasets.

### R1. The Studio way (point and click)

**Do:**

```bash
uv run streamlit run apps/inspector.py
```

Open `http://localhost:8501`. The Studio sets `KNOTWORK_NETWORK=deny` when it starts.

**See:** five pages across the top, in the order you use them:

| Page | What it is for |
|---|---|
| **Studio** | Make one puzzle, watch it certify, and see the evidence |
| **Model Arena** | Run vision models on certified puzzles and export a report |
| **Forensics** | Fault proofs, the fault matrix, and counterfactual twins |
| **Human Eval** | Solve blind puzzles yourself and compare with three models |
| **Export** | Write a dataset in the formats training and evaluation tools read |

**Guided mode** is on by default. It shows a five-step strip, a page guide and a 60-second Quick
Tour. Turn it off under *System & Guide* once you know your way around.

**Make your first puzzle:**

1. Pick a plugin. *Rack patch-bay* or *Tangle* are good first picks; all six are in the list.
2. Pick a preset (see the table below), or set the dials yourself.
3. Press **Generate & Certify Task**.
4. Switch the view to compare what the model sees with what the kernel checked:
   - **Beauty:** the picture a model sees.
   - **Witness Overlay:** the kernel's evidence drawn on the picture.
   - **ID Buffer:** every object in its own flat colour.
   - **CVD Simulation:** the picture as a colour-blind viewer sees it.
   - **vCoT Steps:** each reasoning step with a box around the pixels it read.
5. Tag it and press **Add to Working Set**, or **Quick test in Arena**.

The four presets:

| Preset | Reasoning load | Visual stress | Occlusion | Cables |
|---|---|---|---|---|
| **Clean** | low (0.2) | none | none | every cable a unique colour |
| **Hard logic** | high (0.9) | low (0.2) | high (0.6) | automatic |
| **High stress** | medium (0.4) | high (0.8), aged surface | medium (0.4) | all one colour (mono) |
| **CVD** | medium (0.4) | automatic | automatic | unique colours, checked for colour blindness |

**Batch builds in the Studio** work for `tangle`, `gauge` and `panel`, which have a section in
`configs/default_profile.yaml`. For `meterboard`, `pcb` and `rack_patch`, use the Studio for single
puzzles and the command line for datasets.

**Fix:**
- Blank page or "port in use": `uv run streamlit run apps/inspector.py --server.port 8600`.
- A puzzle comes back **QUARANTINED**: that is the kernel doing its job. Read the code on screen
  and look it up in [Appendix C](#appendix-c-error-codes-in-plain-english), then press Generate
  again for a new scene.

### R2. The command-line way (datasets)

**Do:**

```bash
uv run knot generate --plugin meterboard --n 4 --seed 7 --twins --out data/meters
```

`data/`, `export/` and `bench/` at the repository root are git-ignored, so they are safe places for
practice output.

**See** (about 1.5 minutes on one machine for this size):

```
generate: meterboard 4 base items, 12 bundles, fq=0.000
```

- **4 base items:** you asked for 4 with `--n 4`.
- **12 bundles:** each base item also got a causal twin and a nuisance twin (`--twins`).
- **fq=0.000:** the false-quarantine rate on clean scenes. It should be 0 or very close to it.

**Fix:**
- `fq` well above 0: something is off with fonts or rendering. Run `uv run knot selftest`.
- Fewer bundles than expected: open `data/meters/stats.json` and look at `n_quarantined` and
  `by_code`.

### R3. The knobs you can turn

Every flag below works with `knot generate`.

| Flag | What it changes | Values |
|---|---|---|
| `--plugin` | the puzzle type | `tangle`, `gauge`, `panel`, `rack_patch`, `meterboard`, `pcb` |
| `--n` | how many base puzzles | 1 or more |
| `--seed` | which puzzles you get; the same seed gives the same dataset | 0 or more |
| `--twins / --no-twins` | add a causal and a nuisance twin per puzzle | on or off |
| `--families` | only these question families, comma separated | e.g. `P1_READ_TRACE,P6_BYPASS` |
| `--split` | which split the bundles belong to | `dev`, `test`, `sealed`, `ood` |
| `--reasoning-load` | how many steps the reasoning takes | 0 to 1 |
| `--visual-stress` | how hard the picture is to read | 0 to 1 |
| `--occlusion-level` | how many distractors cover the scene | 0 to 1 |
| `--color-regime` | how cables are coloured | `unique`, `partial`, `mono` |
| `--profile` | a whole settings file | `configs/default_profile.yaml`, or `configs/frontier_profile.yaml` for the largest scenes |
| `--holdout-family` | keep a family out of training splits, for `--split ood` | a family name, repeatable |
| `--holdout-param` | keep a parameter range out | e.g. `strands=9:10`, repeatable |
| `--workers` | parallel processes; 0 means one per CPU minus one | 0 or more |
| `--beacon` | where the freshness seed comes from | `offline` (default), `drand`, `nist` |
| `--shard-size` | slots per bundle shard, for very large runs | 0 or more |

Two words worth knowing:

- **Causal twin:** the smallest edit that **changes** the answer. In the run above, the base
  puzzle's answer was `67` and its causal twin's answer was `44`.
- **Nuisance twin:** a restyle that **keeps** the answer. A model that is right on the base and
  wrong on its nuisance twin is reacting to style, not content.

> **Remember R:** *plugin, n, seed, twins.* Those four flags make a dataset. The rest tune it.

---

## I: Inspect

*Trust, but check.* Every command here reads files only, so you can run it on a dataset someone
else made.

### I1. Re-verify a dataset

**Do:**

```bash
uv run knot verify data/meters
```

**See:**

```
verify: 12/12 bundles ok
```

`verify` runs no plugin code. For every bundle it checks the file digests, recomputes the bundle
id, and runs the kernel again on the saved pixels. It also writes `data/meters/verify_report.json`.

**Fix:** when a bundle fails, the command exits with code 1 and the report names it. In this
example one pixel of a picture was changed by hand:

```json
{
 "failures": [
  {
   "bundle_id": "kw-ba174e235b23f65123b0",
   "codes": ["E_DIGEST_MISMATCH"],
   "detail": "files: beauty.png; bundle_id kw-ba174e235b23f65123b0 != recomputed kw-f7ee1c60493c0867dbd4"
  }
 ],
 "n_bundles": 12,
 "n_ok": 11,
 "ok": false
}
```

Digests are taken over the **decoded pixels**, not the file bytes. Re-saving a PNG with a different
compressor does not break a bundle; changing any pixel does.

### I2. Read one bundle

**Do:**

```bash
ls data/meters/bundles/ | head -3
python3 -m json.tool data/meters/bundles/<a bundle id>/task.json | less
```

**See:** a bundle folder holds:

```
beauty.png        the picture a model sees
id_buffer.png     every object painted with its own id
masks/            one PNG per object: obj_00001.png, obj_00002.png, ...
claims.json       what the generator claims is in the picture
manifest.json     every object, its kind and its label
task.json         the question, the answer, the certificate and the twins
```

The parts of `task.json` you will read most:

| Key | What it holds |
|---|---|
| `question.text` | the question exactly as a model sees it |
| `question.steps` | the program the kernel runs, e.g. `TRACE`, `GAUGE_OF`, `READ` |
| `answer` | `type`, `value`, `canonical` (the string to grade against) and `tolerance` |
| `certificate.verdict` | `CERTIFIED` or `QUARANTINED` |
| `certificate.d1`, `certificate.d3` | the generator's answer and the kernel's answer |
| `certificate.steps` | every step the kernel took, with its inputs, output and evidence |
| `certificate.checks` | every gate it passed: code, name, measured value, threshold |
| `certificate.kernel_sha256` | which exact kernel issued the certificate |
| `twins` | the ids of the causal and nuisance twins |
| `split`, `family`, `plugin` | where the bundle belongs |

**Fix:** to see a bundle visually instead, open it in the Studio: it shows the same certificate
with the Witness Overlay.

### I3. Understand quarantine

Rejected puzzles never become bundles. Each one is written as a line in
`data/<dataset>/quarantine.jsonl` with its error codes. The totals are in `stats.json`:

```
n_requested 4, n_candidates 12, n_base_certified 4, n_bundles 12,
n_quarantined 0, false_quarantine_rate 0.0,
by_family {P1_READ_TRACE: 2, P3_ARGMAX_PORT: 1, P6_BYPASS: 1}
```

When a scene has several problems, codes are listed in priority order, so the first one is the most
basic failure. [Appendix C](#appendix-c-error-codes-in-plain-english) explains each code.

### I4. Prove the kernel catches faults

The fault matrix injects 16 kinds of deliberate damage (M1 to M16) into clean scenes and checks
that each one is caught with the **exact** expected code.

**Do:**

```bash
uv run knot mutate --fault M3 --n 1 --seed 1 --out bench/mutate_m3.json   # one fault, seconds
uv run knot mutate --fault all --n 4 --seed 1 --out bench/mutate_all.json # all 16, takes longer
```

**See:**

```
mutate: exact catch 1.000 over 1 injections; clean false-quarantine 0.000
```

- **exact catch:** the share of injected faults caught with the right code. It should be `1.000`.
- **clean false-quarantine:** the share of undamaged control scenes wrongly rejected. Lower is
  better.

**Fix:** an exact catch below 1.000 is a real kernel problem. The JSON report names the fault, the
seed and the code it got instead. [Appendix D](#appendix-d-the-fault-matrix-m1-to-m16) lists what
each fault does.

### I5. Look for shortcuts and repeats

A good dataset cannot be solved without looking properly. `probe` trains cheap "cheater" models
that see only positions, colours, image statistics or the text, and checks whether they beat chance.

**Do:**

```bash
uv run knot probe --data data/meters --out bench/probe.json
uv run knot diversity --data data/meters --out bench/diversity.json --n 16
```

**See:**

```
probe: meterboard n=4 chance=0.417 nearest=0.000, color_match=0.000, gbdt_image_stats=0.000, text_only=0.000
diversity: meterboard n=4 ours=2.04 recolor=1.00
```

- **probe:** every cheater should score near or below `chance`. One that scores well above chance
  means the answer leaks through something other than reading the picture.
- **diversity:** the Vendi score of your scenes, against a baseline that only recolours one scene.
  `2.04` means about twice as many distinct scenes as recolouring would give.

**Fix:** on a tiny dataset like this one, both numbers are noisy. Judge them on at least a few
hundred puzzles.

### I6. Watch the factory itself

**Do:**

```bash
uv run knot telemetry data/meters
uv run knot telemetry --compare data/meters_old data/meters    # exits 1 if the new run is worse
```

**See:** a JSON summary with candidates, certified count, yield and false-quarantine rate, overall
and per family:

```
"aggregate": {"candidates": 12, "certified": 4, "false_quarantine_rate": 0.0,
              "quarantined": 0, "slot_yield": 1.0, "yield_rate": 1.0, ...}
```

**Fix:** `--compare` is made for CI: put it after a generate step and the job fails when yield or
quarantine gets worse.

### I7. Inspect in the Studio

- **Forensics:** the KPI strip (yield, quarantine rate, fault coverage), committed fault proofs
  (a clean render certified next to a faulty one quarantined), and counterfactual twins side by side.
  Start with *Fault proofs*: the committed M3 pair shows `E_LABEL_MISMATCH` being raised.
- **Human Eval:** answer blind certified puzzles yourself, then turn on the witness overlay to see
  why the answer is what it is.

> **Remember I:** *verify, read, mutate, probe.* Verify the files, read the certificate, prove the
> kernel catches faults, and check nothing can be solved by cheating.

---

## C: Consume

*Use the certified data.* Export it, test models on it, find out why they fail, and build training
sets from the failures.

### C1. Export a dataset

**Do:**

```bash
uv run knot export --format all --data data/meters --out export/meters
```

**See:**

```
export: {"harbor": 12, "hf": {"dev": 12}, "manifest": "dataset_manifest.json", "n_bundles": 12, "rlvr": 12, "sealed": 0}
```

| Folder | Format | Use it for |
|---|---|---|
| `harbor/` | one folder per task: `instruction.md`, `environment/`, `solution/`, `tests/`, `task.toml` | agent evaluation harnesses |
| `hf/` | Parquet shards per split | Hugging Face `datasets` and most training code |
| `rlvr/` | `tasks.jsonl` plus `images/`, each row with `prompt`, `answer`, `steps` and `reward_fn` | reinforcement learning with verifiable rewards |
| `dataset_manifest.json` | the SHA-256 of every file written | proving the export was not changed |

Options: `--format harbor|hf|rlvr|manifest|all`, `--limit N` for a sample, `--max-shard-mb` to cap
Parquet shard size. Bundles in the `sealed` split are counted but never exported.

**Fix:** if the counts are lower than `n_bundles`, run `knot verify` on the source first: only
bundles that pass are exported.

Every field of every format, with sample records and which trainer or harness reads it:
[docs/EXPORT_FORMATS.md](docs/EXPORT_FORMATS.md).

### C2. Benchmark models offline

`bench` runs an adaptive staircase: it makes puzzles harder while a model keeps getting them right,
and records every reply.

**Do:**

```bash
uv run knot bench --data data/meters --out bench/meters_mock --offline --client mock
```

**See:**

```
bench: mode=mock models=['mock_a', 'mock_b', 'mock_c'] calls=0 cost=$0.0000 stopped=None
```

It writes `bench_report.json` (the summary), `trials.jsonl` (one line per reply, with `correct`,
`reply` and `answer`) and `derived/`.

Other offline clients: `--client replay --replay-dir <folder>` replays real model replies that
were saved earlier, at no cost. `--dry-run` estimates the cost of a run and never touches the
network.

**Fix:** a `--live` run calls paid models. It needs a human approval file and a `--budget-usd`
cap, and it is never needed to learn Knotwork. See [Appendix G](#appendix-g-safety-and-spending).

### C3. Find out why a model failed

A wrong answer can come from bad **vision** (it misread the picture) or bad **reasoning** (it read
it fine but traced wrongly). Counterfactual twins tell the two apart.

**Do** (using the trials from C2):

```bash
uv run knot counterfactual --data data/meters --failures bench/meters_mock/trials.jsonl --out bench/meters_cf --limit 3
```

**See:**

```
counterfactual: 2 suites, 8 usable twins, 0 bundles not found under data/meters; report bench/meters_cf/report.html
```

For each failed puzzle it builds four certified variants:

| Twin | What changes | If the model now gets it right |
|---|---|---|
| **Perceptual clean** | the picture is cleaned up; the logic stays | the failure was visual noise |
| **Palette swap** | the cable colours rotate; the logic stays | the model was keyed on colours |
| **Reasoning step down** | one crossing is removed from the traced path | the reasoning was too long |
| **Text IR** | the scene is described in words, no picture | it can reason but not see |

Open `report.html` to compare the original and its twins side by side, or `prompts.jsonl` to send
the twins to a model.

**Fix:** a twin marked *unavailable* says why, e.g. a single gauge reading has no reasoning step to
remove.

### C4. Compare models in the Model Arena

**In the Studio:** open **Model Arena**, press **New session**, keep data and results in separate
folders, choose **Offline Mock** (or a live provider and a spend cap), add blocks (one plugin,
preset and sample count each), then **Launch**. The **Report** tab exports HTML, Markdown, JSON,
CSV and a ZIP. Three read-only result views cost nothing to browse: **Showcase** holds the Nov 27
v2 live audit (531 calls, four domains), **Claude Test · Dec 1** holds the six-domain Claude
model test (96 items, each asked twice), and **Colour Ablation · v1** holds the v1 live audit's
colour test (the same 32 tangle scenes with distinct and with identical cable colours; GPT-5.4
drops from 59.4 % to 3.1 %). Their items, models and settings differ, so compare models within one
view, not across them. The app opens on a one-page **Welcome** intro with the same headline; its
**See the colour test in Arena** button jumps straight to that view.

**On the command line:** write a campaign file, for example `artifacts/eric_campaign.yaml`:

```yaml
session_name: ERIC practice campaign
slug: eric-practice
mode: mock
data_mode: generate
data_dir: artifacts/eric_arena/data
results_dir: artifacts/eric_arena
default_models:
  - mock/model-a
  - mock/model-b
blocks:
  - {block_id: meters, domain: panel, preset: Clean, n: 2, seed: 101}
spend_cap_usd: 0.0
repeats: 2
temperature: 0.7
```

**Do:**

```bash
uv run knot arena-run --campaign artifacts/eric_campaign.yaml --report
```

**See:**

```
| block         | model        | accuracy | correct/n | cost    | api errors |
| Panel · Clean | mock/model-a | 75.0%    | 3/4       | $0.0307 | 0          |
| Panel · Clean | mock/model-b | 100.0%   | 4/4       | $0.0307 | 0          |
arena-run: ERIC practice campaign [mock] state=done trials=8/8 spend=$0.0614 results=artifacts/eric_arena
arena-run: report eric-practice_audit_bundle.zip, report.html, report.md, report_metrics.json, trials.csv
```

In mock mode the cost column is a **simulated estimate** of what a live run might cost. No network
call is made and no money is spent.

**Fix:**
- `blocks.0.domain: Input should be 'rack_patch', 'tangle', 'gauge', 'panel', 'meterboard' or 'pcb'`:
  the domain name is misspelt. The Arena and `bench-throughput` take all six domains.
- Stopped halfway? Run the same command again: `arena-run` resumes a campaign.
- `docs/examples/full_v2_live_campaign.yaml` is a full live campaign. It spends real money; read
  [Appendix G](#appendix-g-safety-and-spending) first.

### C5. Guard a model in CI with a regression gate

In the Arena, **Pin to Regression** adds a puzzle a model failed to `regression_suite.yaml`;
**Download** saves the suite for your CI repository. `knot gate` then re-checks a model on every
pinned puzzle.

**Do:**

```bash
uv run knot gate --suite regression_suite.yaml --model mock/model-a --mode mock
```

**See:**

```
| case                    | domain | seed | family        | expected | got | result | note |
| kw-5e5a0c30912cfcdb4792 | panel  | 101  | P1_READ_TRACE | 30       | 30  | PASS   |      |
knot gate: PASS  model=mock/model-a  mode=mock  accuracy=100.0% (1/1)  min=85.0%
```

Exit codes: **0** pass, **1** below `min_accuracy`, **2** the suite is missing or invalid.
`--min-accuracy` overrides the suite's threshold.

### C6. Build a post-training pack

**Do** (on the Arena results from C4):

```bash
uv run knot posttrain-pack --results-dir artifacts/eric_arena
uv run knot posttrain-generate --spec artifacts/eric_arena/posttrain_pack/curriculum_spec.json --split train --out data/train --limit 2
```

**See:** `posttrain-pack` prints a summary and writes `posttrain_pack/` and `posttrain_pack.zip`:

```
"grpo": "2", "sft": "1", "skipped": "0", "train_seed_disjoint": "True",
"zip": "artifacts/eric_arena/posttrain_pack.zip"
```

- **SFT:** correct answers with grounded reasoning, for supervised fine-tuning.
- **DPO:** a right and a wrong reply to the same puzzle, for preference training.
- **GRPO:** puzzles with a verifiable reward, for reinforcement learning.
- **train_seed_disjoint True:** training puzzles never share a seed with the puzzles you tested on.

`posttrain-generate` prints `train: 2/2 certified items written to data/train`. It renders fresh
training puzzles (`--split train`) or fresh out-of-distribution
test puzzles (`--split ood`) from the curriculum the pack wrote. `--approved-only` on the pack
keeps only the rows a person approved in the Studio. What each pack file holds, the reward terms, and how verl, TRL and
other trainers read them: [docs/EXPORT_FORMATS.md](docs/EXPORT_FORMATS.md), sections 4 and 5.

### C7. Score rollouts during RL training

**Do:**

```bash
uv run knot serve-verifier --port 8090
```

Then, from your training code or a second terminal:

```bash
curl -s localhost:8090/health
curl -s -X POST localhost:8090/score -H 'content-type: application/json' \
  -d '{"data_source":"knotwork","solution_str":"The cable reaches M2.\nANSWER: 67","ground_truth":"{\"type\": \"float\", \"value\": 67.0, \"canonical\": \"67\", \"tolerance\": 0.943}"}'
```

**See:**

```
{"status": "ok", "kernel_sha256": "f9b5...", "weights": {"format": 0.15, "grounding": 0.25, "outcome": 0.6}, ...}
{"score": 0.95, "outcome_score": 1.0, "format_score": 0.5, "reward_hack_flag": false, ...}
```

The reward mixes three parts: is the answer right (**outcome**), is it in the expected format
(**format**: `<think>…</think>` then one `\boxed{}` scores 1.0; a bare `ANSWER:` line scores 0.5),
and do its boxes point at the right objects (**grounding**). A right answer with no grounding when
grounding was asked for is flagged as a reward hack and earns no outcome credit.

The server binds to `127.0.0.1`, keeps no state and makes no outbound connections. `POST
/score_batch` takes `{"items": [...]}` for many rollouts at once.

### C8. Write a report

**Do:**

```bash
uv run knot report --artifacts artifacts --out bench/report.html
```

**See:** `report: bench/report.html (917 KB, 4 figures)`, a single self-contained HTML file you can
email or attach.

> **Remember C:** *export, bench, twin, gate.* Export the data, benchmark models, use twins to find
> why they fail, and gate them in CI.

---

## Recipes: five jobs from start to finish

Each recipe is the ERIC loop with real flags. Copy, paste, change the numbers.

### Recipe 1: a 200-puzzle meter evaluation set

```bash
uv run knot generate --plugin meterboard --n 200 --seed 42 --twins --split test --workers 0 --out data/meters_test   # R
uv run knot verify data/meters_test                                                                                  # I
uv run knot probe --data data/meters_test --out bench/meters_test_probe.json                                         # I
uv run knot export --format hf --data data/meters_test --out export/meters_test                                      # C
```

### Recipe 2: test generalisation with a held-out family

```bash
uv run knot generate --plugin panel --n 100 --seed 1 --split dev --holdout-family P4_COUNT_ZONE --out data/panel_dev
uv run knot generate --plugin panel --n 100 --seed 2 --split ood --holdout-family P4_COUNT_ZONE --out data/panel_ood
uv run knot verify data/panel_ood
```

Give every split the **same** holdout. With `--split ood` you get only the held-out structure
(here, only `P4_COUNT_ZONE` puzzles). With any other split you get everything else. So a model
trained on `dev` never sees the held-out family, and `ood` tests whether it generalises rather
than remembers. `--holdout-param gauges=4` holds out a scene size instead; a parameter holdout must
sit at one end of the profile's range.

### Recipe 3: vision or reasoning? Diagnose a model

```bash
uv run knot bench --data data/meters_test --out bench/meters_test_bench --offline --client replay --replay-dir <saved replies>
uv run knot counterfactual --data data/meters_test --failures bench/meters_test_bench/trials.jsonl --out bench/meters_test_cf
```

Open `bench/meters_test_cf/report.html`. If the **Text IR** twin is right where the picture was
wrong, the model can reason but cannot see. If the **Reasoning step down** twin is right, the
chain was too long.

### Recipe 4: a hard stress set for frontier models

```bash
uv run knot generate --plugin pcb --n 50 --seed 9 --profile configs/frontier_profile.yaml \
  --reasoning-load 0.9 --visual-stress 0.8 --color-regime mono --out data/pcb_frontier
uv run knot verify data/pcb_frontier
```

The kernel and every threshold stay the same; only the scenes get bigger and harder.

### Recipe 5: from failures to training data

```bash
uv run knot arena-run --campaign artifacts/eric_campaign.yaml --report                      # test
uv run knot posttrain-pack --results-dir artifacts/eric_arena                               # pack
uv run knot posttrain-generate --spec artifacts/eric_arena/posttrain_pack/curriculum_spec.json --split train --out data/train
uv run knot posttrain-generate --spec artifacts/eric_arena/posttrain_pack/curriculum_spec.json --split ood --out data/ood_eval
uv run knot serve-verifier                                                                 # reward server for RL
```

---

## Appendix A: puzzle types and question families

There are 12 question families across the six plugins.

| Family | Plugins | What it asks |
|---|---|---|
| `T1_TRACE` | tangle, pcb, rack_patch | Follow a cable or trace from one labelled end. Where does it come out? |
| `T2_CROSS` | tangle, pcb, rack_patch | Follow one cable along its whole length. How many times does it cross another cable? |
| `T3_ONTOP` | tangle, pcb | Two named cables cross several times. At crossing number k, which one is on top? |
| `G1_READ` | gauge | What does the dial read? |
| `G2_ZONE` | gauge | Which coloured zone is the needle in? |
| `P1_READ_TRACE` | panel, meterboard | Follow a socket's cable to its meter. What does the meter read? |
| `P2_ZONE_TRACE` | panel | Follow a socket's cable. Which zone is that gauge's needle in? |
| `P3_ARGMAX_PORT` | panel, meterboard | Which socket or feeder ends at the highest reading? |
| `P4_COUNT_ZONE` | panel | How many gauges have their needle in the red zone? |
| `P5_PREMISE_CONTROL` | panel | The question states a gauge's zone, and the statement is true. Say whether it holds (yes), then give the reading. |
| `T_GASLIGHT` | panel | The same question, but the stated zone is false. The right answer says no, then gives the true reading. |
| `P6_BYPASS` | meterboard | Exactly one feeder skips the meters and ends at a blank pad. Which one? |

On a meterboard, the meters are mixed: analogue dials, 7-segment LCDs and LED bars, with units of
W, kW or MW printed beside them. On an LED bar, each lit segment is one equal step from 0 at the
left end toward the value printed at the right end.

---

## Appendix B: what is inside a dataset folder

```
data/meters/
├── bundles/
│   └── kw-<20 hex>/          one folder per certified puzzle (see I2)
├── index.jsonl               one row per bundle: id, plugin, family, split, role, answer
├── lineage.jsonl             where each bundle came from (seed path, twin links)
├── quarantine.jsonl          every rejected candidate, with its codes
├── stats.json                totals: requested, certified, quarantined, by family, by code, seconds
├── telemetry.json            factory metrics read by `knot telemetry`
├── freshness_receipt.json    the beacon and seed that make this dataset reproducible
└── verify_report.json        written by `knot verify`
```

An `index.jsonl` row:

```json
{"answer_canonical": "67", "base_id": null, "bundle_id": "kw-ba174e235b23f65123b0",
 "dir": "bundles/kw-ba174e235b23f65123b0", "family": "P1_READ_TRACE", "plugin": "meterboard",
 "role": "base", "scene_id": "4fba24e5...", "split": "dev"}
```

`role` is `base`, `causal` or `nuisance`. A twin's `base_id` points back to its base puzzle.

Splits: **dev** for development, **test** for evaluation, **sealed** for a hidden test set that is
never exported, **ood** for out-of-distribution tests with held-out families or parameters.

---

## Appendix C: error codes in plain English

Codes are listed in priority order: when a scene has several problems, the first code is the most
basic one.

| Code | What went wrong |
|---|---|
| `E_SCHEMA` | a file is missing or does not match the expected format |
| `E_DIGEST_MISMATCH` | a file's pixels or content changed after it was certified |
| `E_FONT` | the label font is not the pinned font file |
| `E_OOB` | something was drawn off the edge of the image |
| `E_LABEL_MISMATCH` | a printed label does not match what the manifest says |
| `E_UNEXPLAINED_INK` | there is visible ink that no object accounts for |
| `E_BEAUTY_MISMATCH` | the picture a model sees differs from what the masks say |
| `E_ORACLE_GHOST` | reading the visible picture alone did not confirm the kernel's evidence |
| `E_CVD_AMBIGUOUS` | two colours that carry meaning look alike to a colour-blind viewer |
| `E_OCCLUDED_CROSSING` | a crossing the question depends on is hidden under something |
| `E_WITNESS_OCCLUDED` | the background or another object sits where a cable or needle must be on top |
| `E_TANGENT_CROSSING` | two cables cross at too shallow an angle to see clearly |
| `E_ILLEGIBLE_RES` | lines or text are too thin to read at the model's resolution |
| `E_NEEDLE_OFFCENTER` | a needle does not start at its dial's centre |
| `E_ZORDER` | the over/under order at a crossing does not match the claim |
| `E_SCALE_MISMATCH` | a needle or display shows a different value than claimed |
| `E_CROSSING_SPACING` | two crossings are too close together to tell apart |
| `E_TERMINAL_CLEARANCE` | a cable end is too close to another cable's label |
| `E_OCR_FAIL` | the kernel could not read a printed label |
| `E_TRACE_NO_TERMINAL` | following the cable led to no end |
| `E_TRACE_AMBIGUOUS` | following the cable led to more than one end |
| `E_ZONE_UNRESOLVED` | the needle's zone could not be decided |
| `E_AMBIGUOUS_ARGMAX` | the top two readings are too close to call |
| `E_CLAIM_MISMATCH` | a step the generator claimed did not hold in the pixels |
| `E_D1_D3_MISMATCH` | the kernel's answer differs from the generator's answer |
| `E_D1_D2_MISMATCH` | a second independent answer disagrees with the generator's |
| `E_TWIN_INVALID` | a twin does not keep or change the answer the way it should |

---

## Appendix D: the fault matrix, M1 to M16

Each fault is damage injected on purpose. The kernel must catch it with exactly this code.

| Fault | The damage | Expected code |
|---|---|---|
| M1 | a cable end moved off the image | `E_OOB` |
| M2 | wrong over/under order at crossings | `E_ZORDER` |
| M3 | two labels swapped | `E_LABEL_MISMATCH` |
| M4 | a crossing made too shallow | `E_TANGENT_CROSSING` |
| M5 | strokes made too thin | `E_ILLEGIBLE_RES` |
| M6 | a crossing covered by an occluder | `E_OCCLUDED_CROSSING` |
| M7 | a shadow drawn with no object behind it | `E_UNEXPLAINED_INK` |
| M8 | a gauge needle points at the wrong value | `E_SCALE_MISMATCH` |
| M9 | a needle moved off centre | `E_NEEDLE_OFFCENTER` |
| M10 | a cable faded into the background | `E_BEAUTY_MISMATCH` |
| M11 | two panel cables swapped between gauge ports | `E_CLAIM_MISMATCH` |
| M12 | a panel crossing hidden | `E_OCCLUDED_CROSSING` |
| M13 | the target gauge's needle moved | `E_SCALE_MISMATCH` |
| M14 | two gauge port labels swapped | `E_LABEL_MISMATCH` |
| M15 | one segment of the queried LCD dropped | `E_SCALE_MISMATCH` |
| M16 | a meter's printed unit changed | `E_LABEL_MISMATCH` |

---

## Appendix E: glossary

| Term | Meaning |
|---|---|
| **Bundle** | one certified puzzle on disk: picture, masks, question, answer, certificate |
| **Certificate** | the kernel's signed record of how it re-derived the answer |
| **D1 / D3** | the generator's answer / the kernel's answer from the pixels; they must match |
| **D2** | an optional second answer from an independent route; it must also match D1 |
| **Kernel (knotcore)** | the small trusted code that issues certificates; it cannot import plugins or the network |
| **TCB** | trusted computing base: the code you must trust for a certificate to mean anything |
| **Quarantine** | where rejected candidates go, each with its codes |
| **Witness** | the kernel's evidence: which pixels it read for each step |
| **Beauty image** | the anti-aliased picture a model sees |
| **ID buffer** | the same scene with every object painted in its own id |
| **vCoT** | visual chain of thought: reasoning steps tied to boxes on the image |
| **Causal twin** | a minimal edit that changes the answer |
| **Nuisance twin** | a restyle that keeps the answer |
| **Counterfactual twin** | a diagnostic variant of a failed puzzle (clean, palette swap, step down, text) |
| **CVD gate** | the colour-blindness check on colours that carry meaning |
| **OOD split** | puzzles from families or parameter ranges held out of training |
| **Seed path** | the deterministic chain of seeds that reproduces a scene exactly |
| **Freshness receipt** | the record of the beacon value used, so nobody can pre-compute your test set |
| **Canary** | a unique string in every exported task, to detect if it leaks into training data |
| **Vendi score** | a measure of how many truly different scenes a dataset has |
| **Wilson 95% CI** | an honest confidence interval for an accuracy, even at small sample sizes |
| **Staircase** | the bench method that raises difficulty while a model keeps succeeding |
| **RLVR** | reinforcement learning with verifiable rewards |
| **Regression suite** | a pinned list of puzzles a model once failed, re-checked by `knot gate` |

---

## Appendix F: troubleshooting

| You see | Most likely cause | Do this |
|---|---|---|
| `uv: command not found` | uv is not installed | install uv, then `uv sync --locked` |
| a warning about `UV_NATIVE_TLS` | your shell sets an old uv variable | harmless; you can ignore it |
| `knot: command not found` | running outside the project environment | prefix commands with `uv run` |
| the Studio does not open | port 8501 is busy | add `--server.port 8600` |
| a puzzle is QUARANTINED in the Studio | the kernel rejected that scene | read its code in Appendix C, press Generate again |
| `verify` exits 1 | a bundle was changed or is incomplete | read `verify_report.json`; regenerate from the same seed |
| `fq` above 0 on `generate` | clean scenes are being rejected | run `uv run knot selftest`; check the font in `assets/fonts/` |
| `arena-run` rejects a block's `domain` | the name is misspelt | use one of `rack_patch`, `tangle`, `gauge`, `panel`, `meterboard`, `pcb` |
| the Studio says "single items only" | a plugin you added has no section in the profile | add its section, or use `knot generate` for datasets |
| `gate` exits 2 | the suite file is missing or invalid | re-download it from the Arena |
| a command hangs on the network | something tried to call out | keep `KNOTWORK_NETWORK=deny`; only `--live` modes should reach the internet |

---

## Appendix G: safety and spending

- **Everything in this guide is offline and free.** `mock` and `replay` clients make no network
  calls.
- **Live modes spend money.** `knot bench --live`, a live Arena campaign and `knot gate --mode
  live` call paid model APIs. They need an approval and a spend cap (`--budget-usd`,
  `spend_cap_usd`), and they stop when the cap is reached.
- **API keys live in environment variables only**, e.g. `OPENROUTER_API_KEY`. Never paste a key
  into a campaign file, a chat or a commit. Knotwork refuses to write a secret-shaped value into a
  regression suite.
- **The public demo** (`KNOTWORK_PUBLIC_DEMO=1`) locks the Studio to Offline Mock.
- **The sealed split** is never exported, so a hidden test set stays hidden.

---

## Appendix H: every command on one page

| ERIC | Command | What it does |
|---|---|---|
| E | `knot selftest [--seeds-only]` | proves the install with known answers and golden bundles |
| E | `knot plugins` | lists plugins and their status |
| E | `knot new-plugin NAME` | scaffolds a new plugin with conformance tests |
| R | `knot generate` | makes certified bundles |
| R | `knot posttrain-generate` | renders training or OOD puzzles from a curriculum |
| I | `knot verify PATH` | re-verifies bundles from files alone |
| I | `knot mutate` | runs the M1–M16 fault matrix |
| I | `knot probe` | shortcut probes, answer balance, near-duplicates |
| I | `knot diversity` | Vendi score against a recolour-only baseline |
| I | `knot telemetry` | factory metrics, or compares two runs |
| C | `knot export` | Harbor, Hugging Face Parquet, RLVR, manifest |
| C | `knot bench` | staircase benchmark (offline mock or replay; live costs money) |
| C | `knot counterfactual` | diagnostic twins for failed puzzles |
| C | `knot arena-run` | runs or resumes an Arena campaign |
| C | `knot gate` | regression gate for CI (exit 0 / 1 / 2) |
| C | `knot posttrain-pack` | SFT, DPO and GRPO pack from Arena results |
| C | `knot serve-verifier` | local reward server for RL |
| C | `knot report` | self-contained HTML report |
| C | `knot bench-throughput` | measured cost per million certified puzzles |

Every command has `--help`. When in doubt: **E**quip, **R**ender, **I**nspect, **C**onsume.
