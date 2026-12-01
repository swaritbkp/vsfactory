"""The committed Claude model test of 2026-12-01 (`model_tests/runs/2026-11-30/`), read-only.

Three Claude models answered 96 freshly certified items from all six domains, each item twice. The
Model Arena shows the scores from the committed `summary.json`; nothing is recomputed and nothing
calls the network. Missing files mean no panel. These items, models and settings differ from the
v2 live audit, so the two result sets sit side by side and are never merged into one leaderboard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knotwork.arena.schemas import domain_label
from knotwork.render.canvas import REPO_ROOT

RUN = REPO_ROOT / "model_tests" / "runs" / "2026-11-30"
REPORT = REPO_ROOT / "model_tests" / "test_2026-12-01_0140IST.md"
DATE = "2026-12-01"
#: run ids in the summary, shown strongest first, and their display names
MODELS = {"opus": "Claude Opus 5.5", "sonnet": "Claude Sonnet 5.5", "haiku": "Claude Haiku 5.5"}
PLUGIN_ORDER = ("tangle", "rack_patch", "pcb", "gauge", "panel", "meterboard")


@dataclass(frozen=True)
class ClaudeTest:
    summary: dict[str, Any]
    folder: Path
    report: Path

    @property
    def n_items(self) -> int:
        return int(self.summary["n_items"])

    @property
    def chance(self) -> float:
        """Accuracy of uniform guessing over the closed-answer items."""
        return float(self.summary["baselines"]["chance_all_label_items"])

    def models(self) -> list[str]:
        return [m for m in MODELS if m in self.summary["models"]]

    def headline(self) -> list[dict[str, Any]]:
        """One row per model: first-try accuracy with its Wilson 95% interval, then the repeat."""
        rows = []
        for m in self.models():
            s = self.summary["models"][m]
            first, rep = s["first"], s["repeat"]
            rows.append({
                "Model": MODELS[m], "Accuracy": 100.0 * float(first["acc"]),
                "95% CI": f"{float(first['lo']):.0%}–{float(first['hi']):.0%}",
                "Correct": f"{int(first['k'])} / {int(first['n'])}",
                "pass@2": 100.0 * float(rep["pass_at_2"]["acc"]),
                "Same answer twice": 100.0 * float(rep["same_answer"]),
                "Format failures": int(s.get("format_failures", 0)),
            })  # fmt: skip
        return rows

    def by_plugin(self) -> list[dict[str, Any]]:
        """First-try accuracy (%) per domain and model, hardest domains first."""
        plugins = [p for p in PLUGIN_ORDER if any(
            p in self.summary["models"][m]["by_plugin"] for m in self.models())]  # fmt: skip
        rows = []
        for p in plugins:
            row: dict[str, Any] = {"Domain": domain_label(p)}
            for m in self.models():
                cell = self.summary["models"][m]["by_plugin"].get(p)
                row["Items"] = int(cell["n"]) if cell else row.get("Items", 0)
                row[MODELS[m]] = 100.0 * float(cell["acc"]) if cell else None
            rows.append(row)
        top = MODELS[self.models()[0]]
        return sorted(rows, key=lambda r: (r[top] is None, r[top] or 0.0))


def load(folder: Path = RUN, report: Path = REPORT) -> ClaudeTest | None:
    """The committed run, or None when its summary is missing or unreadable."""
    path = folder / "summary.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(summary, dict) or not summary.get("models") or "n_items" not in summary:
        return None
    return ClaudeTest(summary, folder, report)


__all__ = ["DATE", "MODELS", "ClaudeTest", "load"]
