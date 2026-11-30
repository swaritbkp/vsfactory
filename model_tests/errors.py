#!/usr/bin/env python3
"""Classify every wrong first-try answer into one error category (TEST_PLAN.md, error analysis).

The rule is fixed and uses only the bundle's own claims and manifest, never the model's text:

* number questions that route a cable to a meter (P1_READ_TRACE): if the wrong number equals the
  reading of a *different* meter on the board within the item's tolerance, it is a **trace error**
  (right reading, wrong cable); otherwise it is a misread of the target meter, named by its kind
  (**dial misread**, **LCD misread**, **bar miscount**);
* G1_READ: **dial misread**; T1_TRACE, P6_BYPASS: **trace error**; T2_CROSS: **crossing miscount**;
  T3_ONTOP: **layer error**; G2_ZONE, P2_ZONE_TRACE, P4_COUNT_ZONE: **zone error**;
  P3_ARGMAX_PORT: **comparison error**; P5_PREMISE_CONTROL, T_GASLIGHT: **premise error** when the
  yes/no part is wrong, else classified like a read-and-trace
  number (premise judged right, reading wrong);
* no parsable ``ANSWER:`` line: **format failure**.

Writes ``<run>/errors.jsonl`` and prints counts per model.

    uv run python model_tests/errors.py --run model_tests/runs/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FIXED = {
    "G1_READ": "dial misread", "T1_TRACE": "trace error", "P6_BYPASS": "trace error",
    "T2_CROSS": "crossing miscount", "T3_ONTOP": "layer error", "G2_ZONE": "zone error",
    "P2_ZONE_TRACE": "zone error", "P4_COUNT_ZONE": "zone error",
    "P3_ARGMAX_PORT": "comparison error",
}  # fmt: skip
STYLE = {"seg7": "LCD misread", "bar": "bar miscount"}


def number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").split()[0])
    except (ValueError, IndexError):
        return None


def classify(row: dict[str, Any], key: dict[str, Any], data: Path) -> str:
    if not row["format_ok"]:
        return "format failure"
    fam = row["family"]
    want = key["answer"]["value"]
    got_text = row["extracted"]
    if fam in ("P5_PREMISE_CONTROL", "T_GASLIGHT"):  # "<yes|no>; <number>"
        said = got_text.split(";")[0].strip().lower()
        if said != ("yes" if want["premise_holds"] else "no"):
            return "premise error"
        want, got_text = want["value"], got_text.split(";")[-1].strip()
    elif fam != "P1_READ_TRACE":
        return FIXED.get(fam, "other")
    bundle = data / key["bundle"]
    claims = json.loads((bundle / "claims.json").read_text())["claims"]
    manifest = json.loads((bundle / "manifest.json").read_text())
    reads = {c["args"][0]: float(c["expected"]["value"]) for c in claims if c["op"] == "READ"}
    target = next((k for k, v in reads.items() if abs(v - float(want)) < 1e-9), None)
    got, tol = number(got_text), float(key["answer"].get("tolerance") or 0.0)
    if got is not None and any(k != target and abs(got - v) <= tol for k, v in reads.items()):
        return "trace error"
    styles = {d["display_id"]: d["style"] for d in manifest.get("displays", [])}
    return STYLE.get(styles.get(target or "", ""), "dial misread")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run: Path = ap.parse_args().run
    key = {
        r["qid"]: r for r in map(json.loads, (run / "pool" / "key.jsonl").read_text().splitlines())
    }
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
    out, counts = [], defaultdict(Counter)
    for r in rows:
        if r["pass"] != "a" or r["correct"]:
            continue
        cat = classify(r, key[r["qid"]], run / "pool" / "data")
        counts[r["model"]][cat] += 1
        out.append({"model": r["model"], "qid": r["qid"], "plugin": r["plugin"], "family": r["family"],
                    "answer": r["answer"], "extracted": r["extracted"], "category": cat})  # fmt: skip
    with (run / "errors.jsonl").open("w", encoding="utf-8") as fh:
        for e in out:
            fh.write(json.dumps(e, sort_keys=True) + "\n")
    cats = sorted({c for m in counts.values() for c in m})
    print("| Category | " + " | ".join(sorted(counts)) + " |")
    print("|---|" + "---|" * len(counts))
    for c in cats:
        print(f"| {c} | " + " | ".join(str(counts[m][c]) for m in sorted(counts)) + " |")
    print(
        "| total wrong | " + " | ".join(str(sum(counts[m].values())) for m in sorted(counts)) + " |"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
