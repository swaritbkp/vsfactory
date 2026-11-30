#!/usr/bin/env python3
"""Score model replies on the answers-free pool with the repository's own grader (TEST_PLAN.md).

Reads ``<run>/pool/key.jsonl`` and ``<run>/replies/<model>/<pass>_<k>.json`` (lists of
``{"id", "reply"}``) and writes ``<run>/results.jsonl`` (one graded reply per row) and
``<run>/summary.json`` (accuracy with Wilson 95 % intervals, baselines, breakdowns, agreement).

    uv run python model_tests/score.py --run model_tests/runs/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from knotwork.arena.report import wilson  # noqa: E402
from knotwork.knotcore.grading import extract, grade_prediction  # noqa: E402

FIRST, REPEAT = "a", "b"
#: answer-space sizes for uniform guessing where the question lists no options
SPACE = {"T2_CROSS": 7, "G2_ZONE": 3, "P2_ZONE_TRACE": 3}


def ci(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "acc": k / n if n else 0.0, "lo": lo, "hi": hi}


def chance(row: dict[str, Any]) -> float | None:
    """Expected accuracy of a uniform guess (None for number answers: see `midpoint`)."""
    a, fam, d = row["answer"], row["family"], row["difficulty"]
    if a["type"] in ("float", "premise"):
        return None
    if row.get("options"):
        return 1.0 / len(row["options"])
    if fam in SPACE:
        return 1.0 / SPACE[fam]
    if fam == "T1_TRACE":
        return 1.0 / max(int(d.get("n", 2)), 2)
    if fam == "P4_COUNT_ZONE":
        return 1.0 / (int(d.get("n_gauges", 2)) + 1)
    return None


def constant_score(row: dict[str, Any], guess: str) -> float:
    return grade_prediction(f"ANSWER: {guess}", row["answer"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run: Path = ap.parse_args().run
    key = {
        r["qid"]: r for r in map(json.loads, (run / "pool" / "key.jsonl").read_text().splitlines())
    }
    graded: list[dict[str, Any]] = []
    for mdir in sorted(p for p in (run / "replies").iterdir() if p.is_dir()):
        for f in sorted(mdir.glob("*.json")):
            pas = f.stem.split("_")[0]
            for rep in json.loads(f.read_text(encoding="utf-8")):
                row = key[rep["id"]]
                reply = str(rep.get("reply", ""))
                graded.append({"model": mdir.name, "pass": pas, "qid": rep["id"], "plugin": row["plugin"],
                               "family": row["family"], "extracted": extract(reply),
                               "correct": grade_prediction(reply, row["answer"]) == 1.0,
                               "format_ok": bool(extract(reply)), "answer": row["answer"]["canonical"],
                               "reply_tail": reply[-300:]})  # fmt: skip
    with (run / "results.jsonl").open("w", encoding="utf-8") as fh:
        for g in graded:
            fh.write(json.dumps(g, sort_keys=True) + "\n")

    # baselines on the pool (no model involved)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in key.values():
        by_fam[r["family"]].append(r)
    base: dict[str, Any] = {"chance": {}, "majority": {}, "midpoint": {}}
    for fam, rows in sorted(by_fam.items()):
        ch = [c for c in map(chance, rows) if c is not None]
        if ch:
            base["chance"][fam] = sum(ch) / len(ch)
        typ = rows[0]["answer"]["type"]
        if typ == "float":
            vals = sorted(float(r["answer"]["value"]) for r in rows)
            mid = vals[len(vals) // 2]
            base["midpoint"][fam] = sum(constant_score(r, f"{mid:g}") for r in rows) / len(rows)
        elif typ != "premise":
            top = Counter(r["answer"]["canonical"] for r in rows).most_common(1)[0][0]
            base["majority"][fam] = sum(constant_score(r, top) for r in rows) / len(rows)
    pool_chance = [c for c in map(chance, key.values()) if c is not None]
    base["chance_all_label_items"] = sum(pool_chance) / len(pool_chance) if pool_chance else None

    summary: dict[str, Any] = {"n_items": len(key), "baselines": base, "models": {}}
    for model in sorted({g["model"] for g in graded}):
        mine = [g for g in graded if g["model"] == model]
        first = {g["qid"]: g for g in mine if g["pass"] == FIRST}
        second = {g["qid"]: g for g in mine if g["pass"] == REPEAT}
        m: dict[str, Any] = {"first": ci(sum(g["correct"] for g in first.values()), len(first))}
        m["format_failures"] = sum(not g["format_ok"] for g in mine)
        for dim in ("plugin", "family"):
            groups: dict[str, list[bool]] = defaultdict(list)
            for g in first.values():
                groups[g[dim]].append(g["correct"])
            m[f"by_{dim}"] = {k: ci(sum(v), len(v)) for k, v in sorted(groups.items())}
        bands: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for q, g in first.items():
            d, plug = key[q]["difficulty"], key[q]["plugin"]
            cables = d.get("n_strands", d.get("n")) if plug != "gauge" else None
            if cables is not None:
                c = int(cables)
                band = "2-6" if c <= 6 else "7-10" if c <= 10 else "11-20"
                bands["cables"][f"{band} cables"].append(g["correct"])
            if "n_gauges" in d:
                bands["meters"][f"{int(d['n_gauges'])} meters"].append(g["correct"])
            if "n_digital" in d:
                bands["digital"][f"{int(d['n_digital'])} digital meters"].append(g["correct"])
        for dim, groups in bands.items():
            m[f"by_{dim}"] = {k: ci(sum(v), len(v)) for k, v in sorted(groups.items())}
        both = [q for q in first if q in second]
        if both:
            same = sum(
                first[q]["extracted"].strip().upper() == second[q]["extracted"].strip().upper()
                for q in both
            )
            m["repeat"] = {"n": len(both), "same_answer": same / len(both),
                           "pass_at_2": ci(sum(first[q]["correct"] or second[q]["correct"] for q in both), len(both)),
                           "pass_hat_2": ci(sum(first[q]["correct"] and second[q]["correct"] for q in both), len(both)),
                           "second": ci(sum(second[q]["correct"] for q in both), len(both))}  # fmt: skip
        summary["models"][model] = m
    (run / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8"
    )
    for model, m in summary["models"].items():
        f = m["first"]
        print(f"{model}: {f['k']}/{f['n']} = {f['acc']:.3f} [{f['lo']:.3f}, {f['hi']:.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
