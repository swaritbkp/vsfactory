#!/usr/bin/env python3
"""Build the answers-free model-test pool (see TEST_PLAN.md). Offline; no API key, no network.

Generates certified split=test items for every plugin from one fresh root seed, then writes:

* ``<out>/pack/items/<qid>.png``: the 768-px consumption image, the only thing a model sees;
* ``<out>/pack/batches/<pass>_<k>.json``: question texts in a shuffled order per pass;
* ``<out>/key.jsonl``: answers, families, difficulty and bundle paths (never shown to a model).

    uv run python model_tests/build_pool.py --out model_tests/runs/<run>/pool
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SEED = 20261201
PROFILE = REPO / "configs" / "default_profile.yaml"
#: per plugin, the family plan (one entry per certified base item)
PLANS: dict[str, list[str]] = {
    "tangle": ["T1_TRACE"] * 6 + ["T2_CROSS"] * 5 + ["T3_ONTOP"] * 5,
    "pcb": ["T1_TRACE"] * 6 + ["T2_CROSS"] * 5 + ["T3_ONTOP"] * 5,
    "rack_patch": ["T1_TRACE"] * 8 + ["T2_CROSS"] * 8,
    "gauge": ["G1_READ"] * 8 + ["G2_ZONE"] * 8,
    "panel": ["P1_READ_TRACE"] * 3
    + ["P2_ZONE_TRACE"] * 3
    + ["P3_ARGMAX_PORT"] * 3
    + ["P4_COUNT_ZONE"] * 3
    + ["P5_PREMISE_CONTROL"] * 2
    + ["T_GASLIGHT"] * 2,
    "meterboard": ["P1_READ_TRACE"] * 6 + ["P3_ARGMAX_PORT"] * 5 + ["P6_BYPASS"] * 5,
}
PASSES = ("a", "b")
BATCH = 24


def main() -> int:
    from knotwork.pipeline.generate import run_generate
    from knotwork.pipeline.io import read_json, read_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    out: Path = args.out
    data, pack = out / "data", out / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    (pack / "items").mkdir(parents=True)
    (pack / "batches").mkdir()
    rows = []
    for plugin, plan in PLANS.items():
        if not (data / plugin / "index.jsonl").is_file():
            rc = run_generate(plugin, len(plan), data / plugin, SEED, "offline", PROFILE, "test",
                              False, None, args.workers, plan=plan)  # fmt: skip
            if rc != 0:
                print(f"generate {plugin} failed ({rc})", file=sys.stderr)
                return 1
        for r in read_jsonl(data / plugin / "index.jsonl"):
            task = read_json(data / plugin / r["dir"] / "task.json")
            rows.append({"plugin": plugin, "family": r["family"], "bundle": f"{plugin}/{r['dir']}",
                         "bundle_id": r["bundle_id"], "question": task["question"]["text"],
                         "options": task["question"].get("options"), "answer": task["answer"],
                         "difficulty": task["question"].get("difficulty") or {},
                         "verdict": task["certificate"]["verdict"]})  # fmt: skip
    rng = random.Random(SEED)
    rng.shuffle(rows)
    with (out / "key.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            row["qid"] = f"q{i + 1:03d}"
            src = data / row["bundle"] / "beauty.png"
            img = Image.open(src).convert("RGB").resize((768, 768), Image.Resampling.LANCZOS)
            img.save(pack / "items" / f"{row['qid']}.png")
            f.write(json.dumps(row, sort_keys=True) + "\n")
    for p in PASSES:
        order = [r["qid"] for r in rows]
        random.Random(f"{SEED}-{p}").shuffle(order)
        text = {r["qid"]: r["question"] for r in rows}
        for k in range(0, len(order), BATCH):
            batch = [
                {"id": q, "image": f"items/{q}.png", "question": text[q]}
                for q in order[k : k + BATCH]
            ]
            (pack / "batches" / f"{p}_{k // BATCH + 1}.json").write_text(
                json.dumps(batch, indent=1), encoding="utf-8"
            )
    print(
        f"pool: {len(rows)} certified items, {len(PASSES)} passes of {len(rows) // BATCH} batches"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
