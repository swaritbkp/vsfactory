# Knotwork export formats: what they hold and how they're used

Written 16 Dec 2026 against `main` at aa81110; checked and updated 17 Dec 2026 against `main` at
20c4115 (the verl and TRL launchers now train on seed-disjoint items and validate on fresh OOD items,
SPEC D-53). The step-by-step commands are in [ERIC](../ERIC.md), sections C1 and C6; this page
explains what each output holds and which tool reads it.

## 1. The short version

Knotwork exports in two families, from two commands.

* **Dataset formats** come from `knot export` (or the Studio's Export page). They package certified
  puzzles for evaluation and RL: Harbor task folders, Hugging Face parquet, RLVR JSONL, and a
  manifest that fingerprints all of it.
* **The post-training pack** comes from `knot posttrain-pack` (or the Model Arena's Post-Training
  Pack tab). It turns a model evaluation session into training data: grounded chain-of-thought SFT
  records, DPO preference pairs, GRPO prompts for verl, a curriculum plan, a drop-in reward kit and a
  provenance attestation, zipped deterministically.

Everything else Knotwork writes (Arena trial logs, bench reports, counterfactual twin suites,
regression suites, review logs) is evaluation output, covered briefly in section 6.

| Output | Command | File(s) | Main use |
|---|---|---|---|
| Harbor task folders | `knot export --format harbor` | `harbor/<bundle_id>/…` + `harbor/index.jsonl` | Agent and model evaluation in containers; RL rollouts |
| Hugging Face parquet | `knot export --format hf` | `hf/data/<split>-NNNNN-of-MMMMM.parquet` + `hf/README.md` | Publishing on the Hub; eval harnesses; raw material for any fine-tune |
| RLVR JSONL | `knot export --format rlvr` | `rlvr/tasks.jsonl` + `rlvr/images/` | Custom RL loops with Knotwork's grader as the reward |
| Dataset manifest | always written last | `dataset_manifest.json` + `export_summary.json` | Reproducibility, audit, tamper check |
| SFT records | `knot posttrain-pack` | `sft_grounded_vcot.jsonl` | Supervised fine-tuning with grounded reasoning |
| DPO pairs | `knot posttrain-pack` | `dpo_preferences.jsonl` | Preference training |
| GRPO prompts | `knot posttrain-pack` | `grpo_rlvr_verl.parquet` / `.jsonl` | RL with a verifiable reward (verl, TRL) |
| Curriculum | `knot posttrain-pack` | `curriculum_spec.json` | Which domains to train on, how much, and on which seeds |
| RLVR kit | `knot posttrain-pack` | `rlvr_kit/` | Self-contained reward + verl and TRL launch scripts |
| Provenance | `knot posttrain-pack` | `provenance_attestation.json` | Clean-data and seed-disjointness proof |

**How to read this page.** Field lists come straight from the exporter code. Sample records are
built by hand from that code and one real bundle in the repo (`samples/starter_working_set`, bundle
`kw-83522cf5337e23229126`, a `T1_TRACE` cable puzzle whose answer is terminal 4). They are faithful
in shape but not copied from a real export file. Anything not confirmed is marked *Unconfirmed*.

## 2. Where every export starts: the certified bundle

Every format is a repackaging of Knotwork's native bundle. A bundle is one puzzle that the kernel
has re-derived from pixels and certified:

* `beauty.png`: the picture, 1024 px, 2x supersampled. Every export resizes it to the 768 px
  "consumption" size (`CONSUMPTION_PX = 768`).
* `id_buffer.png` and `masks/`: which object owns each pixel, and amodal masks per object. These
  feed the grounded boxes in the SFT trace.
* `manifest.json`, `claims.json`: the render manifest and the claims the scene makes.
* `task.json`: the question program, the answer, the kernel certificate (each reasoning step with
  its evidence), the split, twin links, a canary string and file digests.

An answer in `task.json` looks like this, and every format carries some version of it:

```json
{"canonical": "4", "tolerance": 0.0, "type": "label", "value": "4"}
```

Answer types are `label`, `int`, `float` (with a tolerance), `zone` (green / amber / red) and
`premise` (an object with `premise_holds` and `value`, for false-premise questions).

Three controls apply across all dataset exports:

* **Sealing.** Items in the `test` or `sealed` split that the emission mask selects have their
  answer replaced by `answer_commitment = SHA256(salt || canonical)`. The answer never leaves the
  machine, so a sealed test set cannot leak into anyone's training data. Sealed items are dropped
  from Harbor entirely, because a Harbor task needs its oracle answer.
* **Canary.** Every item carries a string like `KNOTWORK-CANARY-95e12cd6…`. A lab can grep its
  training corpus for it to detect contamination.
* **Human QA filter.** With "Approved items only" (Studio) or `--approved-only` (pack), only items
  whose latest review decision is Approved are exported, and the manifest records `qa_filter`,
  `approved_count` and `candidate_count`.

## 3. Dataset formats from `knot export`

Command: `uv run knot export --data <dataset> --out <dir> --format harbor|hf|rlvr|manifest|all`
(a comma list also works). Code: `src/knotwork/export/`.

### 3.1 Harbor task folders

**What it is.** One self-contained, containerised task per bundle, in the format of the Harbor
framework (the task format behind Terminal-Bench 2). An agent or model reads the instruction, looks
at the image, and writes an answer file. A test script grades it and writes a reward.

**Layout per task** (`harbor/<bundle_id>/`):

| File | What it holds |
|---|---|
| `instruction.md` | The question, the image path `/app/image.png`, options if any, and how to answer: write `/app/answer.json` as `{"answer": <value>}`. Ends with the canary in an HTML comment. |
| `task.toml` | Harbor schema 1.4: name `knotwork/<bundle_id>`, keywords, metadata (category `visual-reasoning`, difficulty, family, bundle id, canary), verifier timeout 120 s, agent timeout 300 s, build timeout 600 s, 1 CPU, 2 GB RAM |
| `environment/Dockerfile` | `python:3.11-slim`, copies `image.png` into `/app` |
| `environment/image.png` | The 768 px picture |
| `solution/answer.json`, `solution/solve.sh` | The oracle: copies the certified answer into the agent's slot. Used to prove the task is solvable (oracle scores 1.0). |
| `tests/test.sh` | Runs `verify.py`; always exits 0 so a crash cannot fail the harness |
| `tests/verify.py` | The kernel's grader source copied verbatim (stdlib only) plus a `main()`. Writes `reward.txt`, `reward.json` (`{"reward": 1.0}` or `0.0`) and `verifier_meta.json` (grader SHA-256, bundle id, parse status) to `/logs/verifier` |
| `tests/expected.json` | The certified answer |

`harbor/index.jsonl` lists every task with `task_name`, `bundle_id`, `instruction_md`, `expected`,
`difficulty`, `tags` and `canary`.

**Difficulty.** Each task gets `easy`, `medium` or `hard` by tertiles within its plugin, from a
score of program depth x 10 + scene size + crossings on the traced path.

**Sample** (`instruction.md`):

```markdown
# Knotwork visual reasoning task `kw-83522cf5337e23229126`

The image is at `/app/image.png` (768 px).

## Question

The image shows cables running from lettered terminals to numbered terminals.
Follow the cable that starts at terminal A. At which numbered terminal does it end?

Options: 1, 2, 3, 4

## How to answer

Write a JSON file `/app/answer.json` of the form `{"answer": <value>}` where `<value>` is a
string label, e.g. {"answer": "7"}.

Answer from the image only.

<!-- KNOTWORK-CANARY-95e12cd6bff7405f97d374d76c171c0f -->
```

`solution/answer.json`: `{"answer": "4"}`. After grading, `/logs/verifier/reward.json`:
`{"reward": 1.0}`.

**How it is used.** Harbor runs each task as a trial: it builds the container, lets an agent work,
runs the tests and collects the reward. Harbor's own documentation names three uses for trial
output: aggregate rewards into an evaluation score, use rewards for RL, and use the trajectories as
SFT data or for failure analysis. NVIDIA's NeMo Gym and NeMo evaluator also read Harbor task
folders. In practice:

1. Export Harbor folders from a certified dataset.
2. Run the oracle once to confirm every task scores 1.0.
3. Point Harbor at the folder with the agent or model to test, and read the mean reward per
   difficulty and family.
4. Optionally keep the trajectories of rewarded runs as training data.

**Trade-offs.** The most portable and most tamper-resistant format: the grader travels inside every
task and its hash is logged. It is also the heaviest (one container per task), it suits agentic
setups more than plain image-question scoring, and it excludes sealed test items. The reward is
binary (1.0 or 0.0); the grounding-aware reward of the post-training pack is not used here.

### 3.2 Hugging Face parquet

**What it is.** The whole dataset as zstd-compressed parquet shards with the image bytes embedded,
plus a dataset card. It loads with one `load_dataset` call and can be pushed to the Hub as is.

**Layout.** `hf/data/<split>-00000-of-0000N.parquet` per split, sharded by `--max-shard-mb`, and
`hf/README.md`. The parquet carries Hugging Face feature metadata so `datasets` decodes `image` as a
picture.

**Columns (19):**

| Column | Type | Content |
|---|---|---|
| `bundle_id`, `plugin`, `family`, `split` | string | Identity. Plugins: tangle, gauge, panel, rack_patch, meterboard, pcb |
| `image` | struct {bytes, path} | 768 px PNG bytes; path `images/<bundle_id>.png` |
| `question` | string | Full question text, including the "End your reply with ANSWER:" line |
| `options` | list of string | Multiple-choice options, empty if none |
| `answer_type` | string | label, int, float, zone or premise |
| `answer` | string | Canonical answer; null when sealed |
| `answer_json` | string | The full answer object as JSON; null when sealed |
| `answer_commitment` | string | SHA-256 commitment when sealed, else null |
| `tolerance` | float | Numeric tolerance (0 for exact answers) |
| `program_json` | string | The question program (steps, difficulty, premise) |
| `certificate_json` | string | The kernel certificate with per-step evidence |
| `steps_json` | string | Compact step trace: op, inputs, output |
| `canary` | string | Contamination canary |
| `twin_role`, `base_id` | string | base / causal / nuisance twin, and the base it came from |
| `difficulty_json` | string | Difficulty knobs plus the computed score |

**Sample row** (image bytes and long JSON shortened):

```json
{"bundle_id": "kw-83522cf5337e23229126", "plugin": "tangle", "family": "T1_TRACE", "split": "dev",
 "image": {"bytes": "<PNG bytes>", "path": "images/kw-83522cf5337e23229126.png"},
 "question": "The image shows cables running from lettered terminals to numbered terminals. Follow the cable that starts at terminal A. At which numbered terminal does it end?\nEnd your reply with a final line of the form 'ANSWER: <label>'.",
 "options": ["1", "2", "3", "4"], "answer_type": "label", "answer": "4",
 "answer_json": "{\"canonical\": \"4\", \"tolerance\": 0.0, \"type\": \"label\", \"value\": \"4\"}",
 "answer_commitment": null, "tolerance": 0.0,
 "steps_json": "[{\"inputs\": [\"tangle/terminal:start_A\"], \"op\": \"TRACE\", \"output\": \"4\"}]",
 "canary": "KNOTWORK-CANARY-95e12cd6bff7405f97d374d76c171c0f", "twin_role": "base", "base_id": null,
 "difficulty_json": "{\"n\": 4.0, \"score\": 14.0}", "program_json": "{…}", "certificate_json": "{…}"}
```

**How it is used.**

* **Publishing and sharing.** Push the `hf/` folder to the Hub; the card already declares the
  license (Apache-2.0), task category, splits, canaries and a sealed-answer note.
* **Benchmarking VLMs.** Evaluation harnesses read parquet directly. In lmms-eval, a custom task is a
  YAML file with `dataset_kwargs.data_files` pointing at the shards, `doc_to_visual` returning the
  image, `doc_to_text` the question, and `process_results` calling Knotwork's `grade_prediction`.
  The card tells users to grade with that function. VLMEvalKit and similar harnesses need a small
  adapter in the same way.
* **Raw material for any fine-tune.** Every field is present (question, image, answer, steps), so
  this is the format to convert from when a trainer wants its own schema: TRL, LLaMA-Factory,
  OpenAI or Gemini JSONL.

**Trade-offs.** The richest and most standard format, but it carries no ready reasoning trace for
SFT (only the compact `steps_json`) and no reward function wiring. Graders must be pointed at
`grade_prediction` themselves; plain exact-match would miss tolerances and hedged answers. Sealed
rows have no answer, which is the point for held-out tests but means they cannot be used for
training.

### 3.3 RLVR JSONL

**What it is.** A minimal reinforcement-learning-with-verifiable-rewards file: prompt, image path,
answer, the kernel's step trace, and the name of the reward function.

**Layout.** `rlvr/tasks.jsonl` and `rlvr/images/<bundle_id>.png` (768 px).

**Fields:** `id`, `prompt` (full question text), `image_path`, `steps` (op, inputs, output per kernel
step), `reward_fn` (`knotwork.knotcore.grading:grade_prediction`), `canary`, `family`, `split`, and
either `answer` (the full answer object) or `answer_commitment` when sealed.

**Sample:**

```json
{"id": "kw-83522cf5337e23229126", "family": "T1_TRACE", "split": "dev",
 "prompt": "The image shows cables running from lettered terminals to numbered terminals. Follow the cable that starts at terminal A. At which numbered terminal does it end?\nEnd your reply with a final line of the form 'ANSWER: <label>'.",
 "image_path": "images/kw-83522cf5337e23229126.png",
 "answer": {"canonical": "4", "tolerance": 0.0, "type": "label", "value": "4"},
 "steps": [{"op": "TRACE", "inputs": ["tangle/terminal:start_A"], "output": "4"}],
 "reward_fn": "knotwork.knotcore.grading:grade_prediction",
 "canary": "KNOTWORK-CANARY-95e12cd6bff7405f97d374d76c171c0f"}
```

**How it is used.** For teams with their own RL loop (OpenRLHF, a custom PPO or GRPO script, an
internal trainer): sample a prompt and image, generate rollouts, score each with
`grade_prediction(reply, answer)`, which returns 1.0 or 0.0. The grader reads the last `ANSWER:`
line and gives 0 to a hedged reply with two different committed answers. The `steps` field allows
process supervision (rewarding intermediate steps), though no exporter here uses it as a reward.

**Trade-offs.** Simple and trainer-neutral, but not in any trainer's native schema: verl wants
`data_source` / `prompt` / `reward_model` fields, TRL wants PIL images and keyword columns. The
post-training pack's GRPO file (section 5.3) is the ready-made version for those two. The reward
here is outcome-only, so it does not resist lucky guesses the way the pack's grounded reward does.

### 3.4 Dataset manifest and export summary

`dataset_manifest.json` (schema `knotwork.dataset-manifest/1`) is written last because it hashes
every other file. It holds:

* `schema_version`, `bundle_schema_versions`, `kernel_version`;
* `git`: HEAD commit and whether the checkout was dirty;
* `kernel_sha256`, `certificate_kernel_sha256`, `certified_by_this_kernel` (true when every bundle
  was certified by this exact kernel);
* `font`: path, pinned hash and actual file hash of the one external asset (DejaVu Sans);
* `n_bundles` and cardinality per plugin, family, split, twin role and family/split pair;
* `sealed`: count and fraction;
* `canaries`, `freshness_receipts`;
* `artifacts`: SHA-256 and byte size of every exported file;
* `qa_filter`, `approved_count`, `candidate_count` when a QA filter was used.

It has no timestamps, so the same bundles from the same checkout give a byte-identical manifest.
`check_manifest` (the Studio's "Verify against files" button) lists any exported file that is
missing, changed or unlisted.

`export_summary.json` is the run's summary: bundle count, sealed count, rows written per format, and
the QA counts.

**How it is used.** Data buyers and auditors use it to confirm that what they received is what was
built: which code, which kernel, which font, how many items per family, and that no file was
altered after export. It is the receipt that goes with a data delivery.

## 4. The post-training pack: overview

Command: `uv run knot posttrain-pack --results-dir <arena session>/results [--approved-only]`, or
the Arena's Post-Training Pack tab. Output: `<results>/posttrain_pack/` and a deterministic
`posttrain_pack.zip` (sorted names, fixed timestamps, so the same input gives the same zip). Code:
`src/knotwork/posttrain/curriculum.py`.

The pack is built from a Model Arena session, meaning certified items plus real replies from the
models that were tested on them. That is what makes it different from the dataset formats: it knows
where each model failed.

**The curriculum logic.** Each (block, model) cell of the session is sorted by accuracy p:

| Regime | Accuracy | Treatment |
|---|---|---|
| Saturated | above 75 % | Little left to learn: down-weighted |
| GRPO Frontier | 20 to 75 % | Peak RL signal: prioritised for GRPO |
| SFT Cold-Start | below 20 % | RL would get almost no signal: teach with SFT first |

The reason: in GRPO, a group of rollouts at success rate p has reward variance p(1 − p). If a model
always fails or always succeeds, every rollout gets the same reward and there is nothing to learn
from. Sampling weights are proportional to max(p(1 − p), 0.02), normalised to 1.

**The shared prompt.** SFT, DPO and GRPO records all use the question with its "End your reply…"
line replaced by this instruction:

> Think step by step inside `<think></think>`. Ground every step with the region you look at as
> `<box>[x1, y1, x2, y2]</box>` on a 0-1000 grid of the image, then give the final answer as
> `\boxed{answer}`.

Items without a grounded trace are skipped and listed under `skipped_items` in the curriculum spec.
On the Nov 27 live session the pack held 55 SFT, 354 DPO and 59 GRPO records with 0 skipped (from
the repo README).

## 5. The post-training pack: each file

### 5.1 `sft_grounded_vcot.jsonl` (supervised fine-tuning)

**Who gets a record.** Every certified item that at least one model failed, plus every item in a
Cold-Start block.

**Fields:** `id`, `image_path`, `domain`, `family`, `seed`, `reason` (`model_failure` or
`cold_start_block`), `messages` (a user turn with an image part and a text part, then an assistant
turn holding the grounded trace) and `vcot_steps` (the trace as structured steps).

The assistant turn is not written by a model. It is built from the bundle's own files: terminal and
label boxes from the manifest, crossings from the kernel's mask overlaps, over/under from the id
buffer, dial and needle from the gauge masks. Every box is the pixel extent of a real object on a
0–1000 grid, and the final answer is the certified one.

**Sample** (trace from the repo README, for a crossing-count question):

```json
{"id": "kw-…", "image_path": "images/kw-….png", "domain": "tangle", "family": "T2_CROSS", "seed": 11,
 "reason": "model_failure",
 "messages": [
  {"role": "user", "content": [
    {"type": "image", "image": "images/kw-….png"},
    {"type": "text", "text": "<question>\nThink step by step inside <think></think>. Ground every step … then give the final answer as \\boxed{answer}."}]},
  {"role": "assistant", "content": "<think>Step 1 (perception): Locate the cable that starts at terminal 10. <box>[762, 114, 803, 178]</box>\nStep 2 (transition): Crossing 1: the cable passes over strand s7. <box>[746, 534, 770, 549]</box>\n…\nStep 5 (conclusion): Counting every crossing along the cable gives 3. Final answer: 3. <box>[611, 534, 770, 796]</box></think>\n\\boxed{3}"}],
 "vcot_steps": ["…structured steps…"]}
```

**What each trainer needs:**

| Trainer | Fits as is? | What to change |
|---|---|---|
| Hugging Face TRL `SFTTrainer` (VLM) | Close | Load each `image_path` as a PIL image into an `images` column and leave a bare `{"type": "image"}` placeholder in the message |
| Axolotl (multimodal, beta) | Close | Axolotl reads `path`, `url`, `base64` or a PIL object under `image`; rename the image part's `image` key to `path`. Set `processor_type: AutoProcessor`, `sample_packing: false`, `remove_unused_columns: false` |
| LLaMA-Factory | Needs conversion | ShareGPT shape: `conversations` with `<image>` in the human turn, an `images` list, and a `dataset_info.json` entry |
| OpenAI vision fine-tuning | Needs conversion | `messages` with `image_url` parts (URL or base64 data URL), max 10 images per example, 10 MB each. OpenAI's docs say its fine-tuning platform is being wound down and is closed to new users |
| Gemini on Vertex AI | Needs conversion | `contents` with role user/model and `parts`, images as `fileData` with a `gs://` Cloud Storage URI. *Unconfirmed*: Google's page body could not be read; this is the documented shape as known |

**Typical process.** Train a LoRA on an open VLM (for example Qwen2.5-VL) with this file for one to a
few epochs, then evaluate on a fresh seed range (section 5.4). The point of SFT here is to teach the
output format (think, box, answer) and grounded looking before RL, especially for Cold-Start domains
where the model is almost always wrong.

**Trade-offs.** Clean labels and real grounding, no model-written text, so no copied
hallucinations. But every trace follows one template style, so a model can learn the template more
than the skill; small packs (55 records in the live session) are too few for a large fine-tune on
their own. Use `knot posttrain-generate` to make more items on the planned training seeds.

### 5.2 `dpo_preferences.jsonl` (preference training)

**Who gets a record.** One pair per failed model reply.

**Fields:** `id` (the trial id), `prompt` (text only), `image_path`, `chosen`, `rejected`,
`chosen_source` (`model:<name>` or `deterministic_vcot`), `rejected_model`, `error_category`,
`chosen_reward`, `rejected_reward`, `bundle_id`, `seed`.

* `rejected` is a real failed reply from a tested model.
* `chosen` is another model's correct reply to the same item when one exists, otherwise the
  certified grounded trace.
* Both replies carry their score from the composite reward (section 5.3), so a trainer can filter
  weak pairs by the reward gap.

**Sample** (the trial id format and the reward values are illustrative):

```json
{"id": "t1:kw-83522cf5337e23229126:gpt-5.4:0", "bundle_id": "kw-83522cf5337e23229126", "seed": 11,
 "prompt": "The image shows cables … At which numbered terminal does it end?\nThink step by step inside <think></think>. Ground every step … \\boxed{answer}.",
 "image_path": "images/kw-83522cf5337e23229126.png",
 "chosen": "<think>Step 1 (perception): Locate the cable that starts at terminal A. <box>[…]</box> … Final answer: 4.</think>\n\\boxed{4}",
 "rejected": "ANSWER: 2",
 "chosen_source": "deterministic_vcot", "rejected_model": "openai/gpt-5.4", "error_category": "…",
 "chosen_reward": 1.0, "rejected_reward": 0.0}
```

**How it is used:**

| Trainer | What to change |
|---|---|
| TRL `DPOTrainer` | Add an `images` column (PIL image from `image_path`). TRL supports VLM DPO and recommends `max_length=None` so image tokens are never cut off |
| Axolotl | Its docs say DPO, KTO and GRPO also train on image datasets with the multimodal setup |
| LLaMA-Factory | ShareGPT with `ranking: true`, `chosen` / `rejected` objects. *Unconfirmed*: its docs show preference data only for text; adding an `images` list is likely but not documented |
| OpenAI preference fine-tuning | *Unconfirmed* whether DPO accepts images |

**Typical process.** Usually run after SFT: SFT teaches the grounded format, DPO then pushes the
model away from its own real mistakes. Filter pairs where `chosen_reward − rejected_reward` is small.

**Trade-offs.** Rejected answers are real failures, not invented ones, so DPO targets actual
weaknesses. The risk is a style mismatch: when `chosen` is the deterministic trace and `rejected` is
a short model reply, the model can learn "long templated answers win" rather than "correct answers
win". Pairs with a model-written `chosen` avoid this, so it is worth checking the split by
`chosen_source`.

### 5.3 `grpo_rlvr_verl.parquet` / `.jsonl` (reinforcement learning)

**Who gets a record.** Every certified item that has a grounded trace, each tagged with its block's
regime and sampling weight.

**Fields** (verl's native schema): `data_source` (`knotwork/<domain>`), `ability`
(`visual_reasoning`), `prompt` (a chat list with `<image>` before the text), `images`
(`[{"image": "images/<id>.png"}]`), `reward_model` (`{"style": "rule", "ground_truth": <answer
JSON>}`) and `extra_info` (bundle id, block, domain, family, seed, kernel hash, `vcot_boxes_1000`
reference boxes, `regime`, `sampling_weight`, `split`: `eval_mined` in the pack; `train` or `ood`
in files written by `knot posttrain-generate`).

**Sample:**

```json
{"data_source": "knotwork/tangle", "ability": "visual_reasoning",
 "prompt": [{"role": "user", "content": "<image>The image shows cables … At which numbered terminal does it end?\nThink step by step inside <think></think>. Ground every step … \\boxed{answer}."}],
 "images": [{"image": "images/kw-83522cf5337e23229126.png"}],
 "reward_model": {"style": "rule", "ground_truth": "{\"canonical\": \"4\", \"tolerance\": 0.0, \"type\": \"label\", \"value\": \"4\"}"},
 "extra_info": {"bundle_id": "kw-83522cf5337e23229126", "block_id": "…", "domain": "tangle", "family": "T1_TRACE", "seed": 11,
   "kernel_sha256": "…", "vcot_boxes_1000": [[…], […]], "regime": "frontier", "sampling_weight": 0.21, "split": "eval_mined"}}
```

**The reward** (`compute_score`, verl's custom-reward signature
`(data_source, solution_str, ground_truth, extra_info)`):

| Term | Weight | What it measures |
|---|---|---|
| Outcome | 0.60 | `grade_prediction` on the `\boxed{}` answer; two different committed answers score 0 |
| Grounding | 0.25 | Mean IoU between predicted boxes and certified boxes, one-to-one matching, divided by the larger box count |
| Format and abstention | 0.15 | Well-formed think / boxed, and calibrated refusal on false-premise questions |

Anti-reward-hacking rules: spraying boxes cannot buy IoU; a box covering 85 % or more of the image
never matches; a wrong answer earns at most half the process credit (always under 0.25); and a
correct answer with no box matched at IoU 0.5 is flagged `reward_hack_flag` and loses its outcome
credit, so a lucky guess scores at most 0.15. Items without reference boxes use outcome and format
only, reweighted 0.80 / 0.20.

**How it is used:**

* **verl (direct).** `rlvr_kit/run_verl_grpo.sh` runs `verl.trainer.main_ppo` with
  `algorithm.adv_estimator=grpo`, `data.image_key=images`, 8 rollouts per prompt, and the reward
  wired through `reward.custom_reward_function.path` / `.name=compute_score`. Default model
  Qwen2.5-VL-7B-Instruct. It trains on `train_data/grpo_rlvr_verl.parquet` when present (else the
  pack's own file), validates on `ood_eval_data/grpo_rlvr_verl.parquet`, refuses to start without
  that OOD file, and refuses when training and validation are the same file (`TRAIN_FILES` /
  `VAL_FILES` override either path). It changes into the pack folder so the relative image paths
  resolve. *Unconfirmed*: not run here; worth one dry run on the installed verl version.
* **TRL (direct).** `rlvr_kit/run_trl_grpo.py` reads the JSONL (seed-disjoint `train_data/` when
  present, else the pack items), loads PIL images, passes `ground_truth`, `extra_info` and
  `data_source` as columns, and uses `trl_reward` (TRL passes every extra dataset column to the
  reward function as a keyword). Default model Qwen2.5-VL-3B-Instruct. TRL's GRPO lists Qwen2-VL,
  Qwen2.5-VL, Gemma 3, LLaVA-NeXT and SmolVLM2 as tested VLMs.
* **Remote reward.** `knot serve-verifier` exposes the same scoring over HTTP on loopback
  (`POST /score`, `/score_batch`), for trainers that call a reward service.

Render the two files the launchers look for from the pack folder (the exact commands are under
`cli` in `curriculum_spec.json`):

```bash
uv run knot posttrain-generate --spec curriculum_spec.json --split train --out train_data
uv run knot posttrain-generate --spec curriculum_spec.json --split ood --out ood_eval_data
```

**Typical process.** SFT on the grounded traces first (for Cold-Start domains), then GRPO on
Frontier items, sampling by `sampling_weight`, then evaluate on the fresh OOD seed range.

**Trade-offs.** The strongest export: a verifiable, grounding-aware reward that resists the usual
RL exploits, shipped with no Knotwork install needed. Two cautions:

* The pack's own GRPO prompts are the evaluated items themselves (`split: eval_mined`). Training on
  them and reporting scores on the same items would be contaminated, which is why the launchers
  prefer `train_data/` and validate only on `ood_eval_data/`. Render both before training.
* The GRPO file includes Saturated and Cold-Start items too, only weighted down. A trainer that
  ignores `sampling_weight` will spend compute where there is little signal.

### 5.4 `curriculum_spec.json`

Schema `knotwork.posttrain.curriculum/1`. Holds the frontier band, the weighting rule, every (block,
model) cell with its accuracy, regime and weight, and per block the evaluated seed range, the number
of training items planned, the training seed range and a fresh OOD evaluation seed range. Training
seeds start at the next multiple of 10,000 above the highest evaluated seed; OOD starts above that.
`seeds.disjoint` records the check, and `cli` holds the exact `posttrain-generate` commands. In the
live session: training seeds 10,000 to 10,599, OOD from 20,000.

**Use:** it is the training plan. `knot posttrain-generate` refuses to run if the seed ranges are not
disjoint, so no training scene can repeat an evaluation scene.

### 5.5 `rlvr_kit/`

* `knotwork_verl_reward.py`: the kernel's grader and the reward module merged into one
  standard-library-only file, with `compute_score` (verl) and `trl_reward` (TRL).
* `run_verl_grpo.sh` and `run_trl_grpo.py`: the launchers described in 5.3. Neither downloads data;
  only the base model is fetched.

**Use:** hand the pack to any team and they can start GRPO without installing Knotwork.

### 5.6 `provenance_attestation.json`

Schema `knotwork.posttrain.provenance/1`: session, git commit, kernel hash, dataset fingerprint, hash
and count of evaluated seeds, training and OOD seed ranges, `train_seed_disjoint`, the flags
`clean_ip_procedural`, `zero_web_scrape` and `zero_pii`, the one external asset (DejaVu Sans font
with hash and license), a plain statement that every image is procedurally rendered and every
answer re-derived by the kernel, SHA-256 of every file in the pack, and the QA filter if used.

**Use:** the data-licensing and compliance record a buyer or lab asks for: no scraped data, no
people, no third-party images, and proof that training and test do not overlap.

## 6. Evaluation outputs (not training formats)

These are written by evaluation commands. They are not export formats, but they are what the
post-training pack is built from and what a report quotes.

* **Arena `results.jsonl`** (one `TrialRecord` per line): trial id, block, item, bundle, model,
  repeat, status, correct, truth, extracted answer, full reply, error category, latency, tokens,
  cost, attempts, simulated flag, time. The latest line per trial id wins, so runs resume after a
  crash.
* **`knot bench` output:** `bench_report.json` (summary), `trials.jsonl` (one line per reply with
  answer, reply, correct, cost) and `derived/`.
* **`knot counterfactual` output:** per failed item, certified twins (clean picture, palette swap,
  one reasoning step removed, text-only description) in `report.html`, with `prompts.jsonl` to send
  the twins to a model. This tells a vision failure from a reasoning failure.
* **`regression_suite.yaml`:** failed items pinned in the Arena (seed, preset, family, certified
  answer), used by `knot gate` as a release check (exit 0 at or above 85 % accuracy by default).
* **`review_log.jsonl`:** every Human QA Approve or Flag decision; the source of the "Approved items
  only" filter.
* **Arena reports:** `report.html`, `report.md`, `_metrics.json`.

## 7. Which format for which job

| You want to… | Use | Why |
|---|---|---|
| Benchmark a VLM or agent, with a grader nobody can tamper with | Harbor folders | Grader and its hash travel inside each task |
| Publish the dataset or run it in an eval harness | HF parquet | Standard, one-line load, rich columns |
| Run your own RL loop with a simple reward | RLVR JSONL | Minimal, trainer-neutral |
| Prove what was delivered and that it was not changed | Dataset manifest | Per-file hashes, kernel and git state |
| Teach a model grounded step-by-step reading | SFT vCoT JSONL | Model-free traces with real boxes |
| Correct a model's real mistakes | DPO pairs | Rejected answers are actual failures |
| RL with a reward that punishes lucky guesses | GRPO parquet + RLVR kit | verl and TRL ready, grounding-gated reward |
| Decide what to train on and keep test clean | Curriculum spec + `posttrain-generate` | Frontier weighting, seed-disjoint ranges |
| Answer a buyer's data-provenance questions | Provenance attestation | Clean-IP, no scrape, no PII, disjointness |

A full training cycle with Knotwork, end to end:

1. Generate and certify a dataset; export HF parquet and run models in the Model Arena.
2. Build the post-training pack from the session; read the curriculum to see which domains are
   Frontier and which are Cold-Start.
3. Render fresh training items on the planned training seeds, and fresh OOD items for validation.
4. SFT on grounded traces (Cold-Start domains first).
5. Optionally DPO on real failure pairs.
6. GRPO with the Knotwork reward on Frontier domains.
7. Evaluate on the OOD seed range, ideally through Harbor folders or sealed HF splits, and attach the
   manifest and attestation to the result.

## 8. Gaps and things to check

* **No ready file for OpenAI, Gemini, LLaMA-Factory or Axolotl.** Each needs a small converter from
  the SFT or DPO JSONL (field renames and image encoding). OpenAI's fine-tuning platform is being
  wound down according to its own docs, so Gemini on Vertex and open-model trainers are the more
  relevant targets.
* **SFT and DPO image parts use an `image` key holding a path.** Axolotl reads `image` as a PIL
  object and a path under `path`; TRL wants a separate `images` column. A one-line rename or load
  step fixes each.
* **The launchers need `train_data/` and `ood_eval_data/` rendered first** (section 5.3); without the
  OOD file the verl launcher stops with a message rather than validating on its training data.
* **The verl launcher was not run here.** The image dict and relative paths look right against
  verl's loader, but one dry run is worth doing.
* *Unconfirmed*: exact Gemini tuning JSONL limits and field names; whether OpenAI DPO accepts
  images; LLaMA-Factory's documented support for image preference data.

## Sources

Code (`src/knotwork/export/`: `run.py`, `harbor.py`, `hf.py`, `rlvr.py`, `manifest.py`,
`records.py`; `src/knotwork/posttrain/curriculum.py`, `reward.py`;
`src/knotwork/knotcore/grading.py`, `contracts.py`; `src/knotwork/arena/schemas.py`; `README.md`,
`DATA_CARD.md`, `ERIC.md`; sample bundle
`samples/starter_working_set/bundles/kw-83522cf5337e23229126/task.json`).

Outside documentation:

* Harbor task format: https://docs.harborframework.com/tasks/overview
* NVIDIA NeMo Gym, Harbor tasks: https://docs.nvidia.com/nemo/gym/data/taskfolders/harbor-tasks
* verl custom reward function: https://verl.readthedocs.io/en/v0.3.x/preparation/reward_function.html
* verl data preparation: https://verldoc.readthedocs.io/en/latest/preparation/prepare_data.html
* TRL DPO trainer: https://huggingface.co/docs/trl/dpo_trainer
* TRL GRPO trainer: https://huggingface.co/docs/trl/en/grpo_trainer
* Axolotl multimodal: https://docs.axolotl.ai/docs/multimodal.html
* LLaMA-Factory data formats: https://github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md
* OpenAI vision fine-tuning: https://developers.openai.com/api/docs/guides/vision-fine-tuning
* Vertex AI Gemini supervised tuning data: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare
* lmms-eval task guide: https://cdn.jsdelivr.net/gh/EvolvingLMMs-Lab/lmms-eval@main/docs/guides/task_guide.md
