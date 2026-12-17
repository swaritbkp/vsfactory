"""Admission control for Live Demo Runs on the server's key (`KNOTWORK_DEMO_SERVER_LIVE=1`).

Every live launch in that tier calls `admit` first. A launch is refused, and nothing is spent, when:

* this browser session has started `SESSION_RUNS_PER_HOUR` live runs in the last hour, or this
  server instance has started `runs_per_hour()` (env `KNOTWORK_DEMO_LIVE_RUNS_PER_HOUR`);
* the key's total spend, read from OpenRouter's own counter (`GET /api/v1/key`, field `usage`),
  plus the caps of runs admitted in the last `RESERVE_S` seconds, plus this run's cap would pass
  the total demo budget (env `KNOTWORK_DEMO_SPEND_CAP_USD`, default $20). OpenRouter's counter is
  shared by every instance and survives restarts, so it is the real total; give the demo its own
  key so the counter holds demo spend only. The counter only sees calls already billed, so runs
  admitted but still running are reserved at their full cap: near the budget, parallel launches
  are refused cleanly instead of failing midway on the key's own limit. A finished run stays
  reserved until its window ends (it is then counted twice), which only closes live runs a little
  early, never late;
* the spend counter cannot be read (fail closed: no reading, no live run).

The run ledger is a small JSONL file in the shared sandbox base, per server instance (Cloud Run
storage is per instance and lost on restart); the dollar budget does not depend on it. The key is
used only as the bearer token of that one GET and is never written, logged or returned.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from knotwork import net

KEY_INFO_URL = "https://openrouter.ai/api/v1/key"
BUDGET_ENV = "KNOTWORK_DEMO_SPEND_CAP_USD"
RUNS_ENV = "KNOTWORK_DEMO_LIVE_RUNS_PER_HOUR"
DEFAULT_BUDGET_USD = 20.0
DEFAULT_RUNS_PER_HOUR = 12
SESSION_RUNS_PER_HOUR = 3
WINDOW_S = 3600.0
#: how long an admitted run's cap stays reserved: a 5-item, 3-model run with retries finishes
#: well inside it, and OpenRouter's counter has caught up by then
RESERVE_S = 900.0
LEDGER = "server_live_ledger.jsonl"
_LOCK = threading.Lock()

REFUSED_RATE_SESSION = (
    "You have started {n} live runs in the last hour, the most one visitor may start. Offline "
    "Mock still works; live runs open again later."
)
REFUSED_RATE_SERVER = (
    "The live demo has reached its limit of {n} live runs per hour. Offline Mock still works; "
    "live runs open again later."
)
REFUSED_BUDGET = (
    "The live demo budget of ${budget:.2f} is used up or held by runs in progress, so live runs "
    "are closed for now. Offline Mock still works."
)
REFUSED_UNKNOWN = (
    "The live demo could not check its remaining budget, so this run was not started. Try again "
    "in a minute, or use Offline Mock."
)


def budget_usd() -> float:
    """The total demo budget in USD (env override; a bad value falls back to the default)."""
    try:
        value = float(os.environ.get(BUDGET_ENV, DEFAULT_BUDGET_USD))
    except ValueError:
        return DEFAULT_BUDGET_USD
    return value if value >= 0 else DEFAULT_BUDGET_USD


def runs_per_hour() -> int:
    """Live runs one server instance may start per hour (env override)."""
    try:
        value = int(os.environ.get(RUNS_ENV, DEFAULT_RUNS_PER_HOUR))
    except ValueError:
        return DEFAULT_RUNS_PER_HOUR
    return value if value >= 1 else DEFAULT_RUNS_PER_HOUR


def key_usage(key: str, transport: Any = None) -> float | None:
    """Total USD spent on `key` so far, from OpenRouter's counter; None when it cannot be read."""
    try:
        data = net.get_json(KEY_INFO_URL, timeout=10.0, transport=transport,
                            headers={"Authorization": f"Bearer {key}"},
                            policy_override="openrouter")  # fmt: skip
        usage = data["data"]["usage"]
    except Exception:  # any failure (network, policy, HTTP, shape) fails closed
        return None
    if isinstance(usage, bool) or not isinstance(usage, int | float) or usage < 0:
        return None
    return float(usage)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialise ledger access across threads and, where available, processes."""
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(".lock")
        with lock_path.open("a") as handle:
            try:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX)
            except ImportError:  # Windows: the thread lock above still applies
                pass
            yield


def _recent(path: Path, now: float) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            if now - float(row["t"]) < WINDOW_S:
                cap = float(row.get("cap", 0.0))
                out.append({"t": float(row["t"]), "sid": str(row.get("sid") or ""),
                            "cap": cap if cap >= 0 else 0.0})  # fmt: skip
        except (ValueError, KeyError, TypeError):
            continue
    return out


def admit(
    sid: str | None,
    key: str,
    run_cap_usd: float,
    ledger_dir: Path,
    now: float | None = None,
    transport: Any = None,
) -> str | None:
    """None when this live run may start (and it is recorded), else the reason it may not."""
    stamp = time.time() if now is None else now
    path = ledger_dir / LEDGER
    with _locked(path):
        recent = _recent(path, stamp)
        mine = [r for r in recent if sid and r["sid"] == sid]
        if len(mine) >= SESSION_RUNS_PER_HOUR:
            return REFUSED_RATE_SESSION.format(n=SESSION_RUNS_PER_HOUR)
        if len(recent) >= runs_per_hour():
            return REFUSED_RATE_SERVER.format(n=runs_per_hour())
        spent = key_usage(key, transport)
        if spent is None:
            return REFUSED_UNKNOWN
        reserved = sum(r["cap"] for r in recent if stamp - r["t"] < RESERVE_S)
        if spent + reserved + run_cap_usd > budget_usd():
            return REFUSED_BUDGET.format(budget=budget_usd())
        rows = [*recent, {"t": stamp, "sid": sid or "", "cap": float(run_cap_usd)}]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), "utf-8")
        tmp.replace(path)
    return None


__all__ = [
    "BUDGET_ENV", "DEFAULT_BUDGET_USD", "DEFAULT_RUNS_PER_HOUR", "KEY_INFO_URL", "LEDGER",
    "REFUSED_BUDGET", "REFUSED_RATE_SERVER", "REFUSED_RATE_SESSION", "REFUSED_UNKNOWN",
    "RESERVE_S", "RUNS_ENV", "SESSION_RUNS_PER_HOUR", "WINDOW_S", "admit", "budget_usd", "key_usage",
    "runs_per_hour",
]  # fmt: skip
