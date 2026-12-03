"""The v1 live audit's colour ablation (`samples/live_run/`), read-only.

In the v1 Phase 5 live run (committed 2026-11-25), three vision models traced the same 32 tangle
cables twice: once with every cable a distinct colour and once with every cable the same colour.
The braid, the geometry and the question are identical; only the cable colours change. A model
that follows the cable should score about the same on both. A model that matches colours instead
collapses when colour is taken away.

Accuracy and the exact McNemar test are recomputed here from the per-trial records
(`trials.jsonl`, blocks `ablation:unique` and `ablation:mono`), paired by the base bundle id, and
checked against the run's own summary (`bench_live_summary.json`). Nothing calls the network.
Missing or inconsistent files mean no panel. These items, models and settings differ from the
Nov 27 v2 audit and the Dec 1 Claude test, so the results are shown on their own.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knotwork.arena.showcase import short
from knotwork.render.canvas import REPO_ROOT

RUN = REPO_ROOT / "samples" / "live_run"
FIGURE = REPO_ROOT / "docs" / "figures" / "fig01_colour_ablation.png"
#: an example matched pair from the committed bench fixtures (same braid, colours changed); not
#: one of the 32 audit items, so the page labels it as an illustration
PAIR_BASE = "kw-9ae86542db72ccb7785f"
FIXTURES = REPO_ROOT / "tests" / "bench" / "fixtures" / "data"
COMMITTED = "2026-11-25"
UNIQUE, MONO = "ablation:unique", "ablation:mono"
#: slots in the order the run used them
SLOTS = ("vlm_a", "vlm_b", "vlm_c")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for `b` and `c` discordant pairs (binomial, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return float(min(1.0, 2.0 * tail))


@dataclass(frozen=True)
class ModelResult:
    slug: str
    pairs: int
    unique_correct: int
    mono_correct: int
    only_unique: int  # right with distinct colours, wrong with one colour
    only_mono: int  # right with one colour, wrong with distinct colours

    @property
    def name(self) -> str:
        return short(self.slug)

    @property
    def acc_unique(self) -> float:
        return self.unique_correct / self.pairs

    @property
    def acc_mono(self) -> float:
        return self.mono_correct / self.pairs

    @property
    def drop_pp(self) -> float:
        return 100.0 * (self.acc_unique - self.acc_mono)

    @property
    def p_value(self) -> float:
        return mcnemar_exact(self.only_unique, self.only_mono)


@dataclass(frozen=True)
class ColourAblation:
    models: list[ModelResult]
    chance_mono: float
    folder: Path

    @property
    def pairs(self) -> int:
        return self.models[0].pairs

    def lead(self) -> ModelResult:
        """The model with the largest drop: the headline."""
        return max(self.models, key=lambda m: m.drop_pp)

    def rows(self) -> list[dict[str, Any]]:
        return [{
            "Model": m.name, "Distinct colours": 100.0 * m.acc_unique,
            "One colour": 100.0 * m.acc_mono, "Drop (pp)": m.drop_pp,
            "Matched pairs": m.pairs,
            "Right only with colour": m.only_unique, "Right only without": m.only_mono,
            "Exact McNemar p": format_p(m.p_value),
        } for m in self.models]  # fmt: skip

    def pair_images(self) -> tuple[Path, Path] | None:
        """(one colour, distinct colours) renders of the example fixture pair, if present."""
        mono = FIXTURES / "tangle" / "bundles" / PAIR_BASE / "beauty.png"
        colour = FIXTURES / "_derived" / "ablation" / PAIR_BASE / "beauty.png"
        return (mono, colour) if mono.is_file() and colour.is_file() else None


def format_p(p: float) -> str:
    """`0.375`, `0.065`, or `4.0e-05` for small values."""
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def _pairs(trials: list[dict[str, Any]], slot: str) -> tuple[dict[str, bool], dict[str, bool]]:
    def block(name: str) -> dict[str, bool]:
        return {str(t["key"]).split(":", 1)[1]: bool(t["correct"]) for t in trials
                if t.get("slot") == slot and t.get("block") == name}  # fmt: skip

    return block(UNIQUE), block(MONO)


def load(folder: Path = RUN) -> ColourAblation | None:
    """The committed run, or None when its files are missing, unreadable or disagree."""
    try:
        summary = json.loads((folder / "bench_live_summary.json").read_text(encoding="utf-8"))
        trials = [json.loads(line) for line in
                  (folder / "trials.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]  # fmt: skip
        models: list[ModelResult] = []
        chance = None
        for slot in SLOTS:
            info = summary["models"][slot]
            unique, mono = _pairs(trials, slot)
            keys = sorted(set(unique) & set(mono))
            if not keys or len(keys) != len(unique) or len(keys) != len(mono):
                return None
            result = ModelResult(
                slug=str(info["slug"]), pairs=len(keys),
                unique_correct=sum(unique[k] for k in keys),
                mono_correct=sum(mono[k] for k in keys),
                only_unique=sum(unique[k] and not mono[k] for k in keys),
                only_mono=sum(mono[k] and not unique[k] for k in keys),
            )  # fmt: skip
            recorded = info["color_ablation"]
            if (int(recorded["n"]) != result.pairs
                    or abs(float(recorded["acc_unique"]) - result.acc_unique) > 1e-4
                    or abs(float(recorded["acc_mono"]) - result.acc_mono) > 1e-4):  # fmt: skip
                return None  # the trial records and the run's summary must agree
            chance = float(recorded["chance_mono"])
            models.append(result)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    if chance is None or len({m.pairs for m in models}) != 1:
        return None
    return ColourAblation(models, chance, folder)


__all__ = ["COMMITTED", "FIGURE", "ColourAblation", "ModelResult", "format_p", "load",
           "mcnemar_exact"]  # fmt: skip
