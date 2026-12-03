#!/usr/bin/env python3
"""Print the report's tables (Markdown) from one run folder, so every number in the report is
reproducible from files.

    uv run python model_tests/tables.py --run model_tests/runs/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from knotwork.arena.report import wilson  # noqa: E402


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "n/a"


def cell(c: dict[str, Any]) -> str:
    return pct(c["k"], c["n"])


def faults(run: Path) -> None:
    files = sorted((run / "repo_tests" / "fault_matrix").glob("mutate_*.json"))
    if not files:
        return
    print("### Fault matrix (exact expected code), by fault, pooled over seeds\n")
    seeds = [f.stem.split("_")[1] for f in files]
    reps = [json.loads(f.read_text()) for f in files]
    print("| Fault | Plugin | Expected code | " + " | ".join(seeds) + " | Pooled |")
    print("|---|---|---|" + "---|" * len(seeds) + "---|")
    tot_k = tot_n = 0
    for fault in sorted(reps[0]["faults"], key=lambda x: int(x[1:])):
        rows = [r["faults"][fault] for r in reps]
        k, n = sum(r["caught_exact"] for r in rows), sum(r["injected"] for r in rows)
        tot_k, tot_n = tot_k + k, tot_n + n
        per = " | ".join(f"{r['caught_exact']}/{r['injected']}" for r in rows)
        print(f"| {fault} | {rows[0]['plugin']} | {rows[0]['expected']} | {per} | {pct(k, n)} |")
    ck = sum(r["clean"]["quarantined"] for r in reps)
    cn = sum(r["clean"]["n"] for r in reps)
    codes: dict[str, int] = defaultdict(int)
    for r in reps:
        for c, v in r["clean"]["codes_seen"].items():
            codes[c] += v
    print(f"\nAll faults: {pct(tot_k, tot_n)}. Clean controls quarantined: {pct(ck, cn)}"
          f" (codes: {dict(codes) or 'none'}).\n")  # fmt: skip


def certification(run: Path) -> None:
    files = sorted((run / "repo_tests" / "certification").glob("stats_*.json"))
    if not files:
        return
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for f in files:
        s = json.loads(f.read_text())
        a = agg[s["plugin"]]
        a[0] += int(s["n_base_certified"])
        a[1] += int(s["n_candidates"])
        a[2] += int(s["plugin_errors"]["n"])
    print("### Certification rate (certified base items / candidates the kernel judged)\n")
    print("| Plugin | Certified / candidates | Plugin errors (skipped scenes) |")
    print("|---|---|---|")
    for p, (k, n, e) in sorted(agg.items()):
        print(f"| {p} | {pct(k, n)} | {e} |")
    print()


def models(run: Path) -> None:
    path = run / "summary.json"
    if not path.is_file():
        return
    s = json.loads(path.read_text())
    ms = s["models"]
    print("### Accuracy, first try\n")
    print("| Model | Accuracy [Wilson 95 %] | Second try | pass@2 | pass^2 | Same answer twice |")
    print("|---|---|---|---|---|---|")
    for m, v in ms.items():
        r = v.get("repeat", {})
        print(f"| {m} | {cell(v['first'])} | {cell(r['second']) if r else '-'} | "
              f"{cell(r['pass_at_2']) if r else '-'} | {cell(r['pass_hat_2']) if r else '-'} | "
              f"{100 * r['same_answer']:.0f} % |" if r else f"| {m} | {cell(v['first'])} | - | - | - | - |")  # fmt: skip
    for dim in ("plugin", "family", "cables", "meters", "digital"):
        keys = sorted({k for v in ms.values() for k in v.get(f"by_{dim}", {})})
        if not keys:
            continue
        print(f"\n### By {dim}, first try\n")
        print(f"| {dim.title()} | " + " | ".join(ms) + " |")
        print("|---|" + "---|" * len(ms))
        for k in keys:
            print(f"| {k} | " + " | ".join(cell(v[f'by_{dim}'][k]) if k in v.get(f'by_{dim}', {}) else '-' for v in ms.values()) + " |")  # fmt: skip
    b = s["baselines"]
    print("\n### Baselines on the same items (no model)\n")
    print("| Family | Chance (uniform guess) | Always-majority | Constant midpoint |")
    print("|---|---|---|---|")
    fams = sorted(set(b["chance"]) | set(b["majority"]) | set(b["midpoint"]))
    for f in fams:
        vals = [b[x].get(f) for x in ("chance", "majority", "midpoint")]
        print(
            f"| {f} | " + " | ".join("-" if v is None else f"{100 * v:.1f} %" for v in vals) + " |"
        )
    if b.get("chance_all_label_items") is not None:
        print(f"\nUniform guessing over all items with a closed answer set: "
              f"{100 * b['chance_all_label_items']:.1f} %.")  # fmt: skip
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run
    faults(run)
    certification(run)
    models(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
