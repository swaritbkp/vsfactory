"""Public-demo sandbox guard (`KNOTWORK_PUBLIC_DEMO=1`), for a hosted Studio such as Cloud Run.

Off by default: unless the environment variable is exactly `"1"`, every function here is a no-op
(paths pass through unchanged, caps return `None`, the server's API key is readable), so local
`uv run` and self-hosted Docker keep full 100k-item, any-folder capability.

When on:

* every folder a person types (Studio batch output, Arena `data_dir` / `results_dir`, Export output,
  Register existing folder) must resolve, after symlinks and `..`, inside `/tmp/knotwork_demo/`;
  relative paths are placed under it;
* Studio batches, Arena items per block, blocks, repeats and the live spend cap are capped;
* the server never reads `OPENROUTER_API_KEY` (or `.env`), and Model Arena runs Offline Mock only:
  the Live mode and every API key field are hidden, and the launch handler forces `mode="mock"`
  with no key, so no visitor can make the hosted server spend money or reach the network;
* the `Import campaign.yaml` uploader is hidden and external `knotwork.plugins` entry points are
  not loaded (only the four built-in plugins run).

Opt-in second tier, `KNOTWORK_DEMO_ALLOW_BYOK=1` (only meaningful with the demo on): a visitor may
run a **Small Live BYOK Test** with their own key, on OpenRouter or on an HTTPS custom endpoint
that passes `ssrf_guard`. It is capped server-side at `BYOK_LIMITS` (5 items in 1 block, k = 1,
at most $0.50). The server's own `OPENROUTER_API_KEY` and `.env` are still never read, the
visitor's key lives only in their Streamlit session (RAM) and the runner's environment, and every
other demo rule above still holds. Unset or `0`, the demo is exactly the Offline Mock sandbox.

Opt-in third tier, `KNOTWORK_DEMO_SERVER_LIVE=1` (only meaningful with the demo on; it replaces
the BYOK tier when both are set): a visitor may run a **Live Demo Run** on the server's own
OpenRouter key, with no key field anywhere. Capped server-side at `SERVER_LIVE_LIMITS` (5 items in
1 block, k = 1, at most 3 models from `SERVER_LIVE_MODELS`, at most $0.50 per run, OpenRouter
only), and every launch must pass `knotwork.studio.live_budget.admit` (a total budget read from
OpenRouter's own spend counter for the key, plus hourly run limits). The key is read only from the
process environment (never `.env`), handed to the runner through its environment like any other
live run, and never shown, logged or written.
"""

from __future__ import annotations

import os
import re
import shutil
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV = "KNOTWORK_PUBLIC_DEMO"
BYOK_ENV = "KNOTWORK_DEMO_ALLOW_BYOK"
SERVER_LIVE_ENV = "KNOTWORK_DEMO_SERVER_LIVE"
SESSION_ENV = "KNOTWORK_DEMO_SESSION_ID"
SESSION_ID_RE = re.compile(r"^s_[0-9a-f]{8}$")
SANDBOX_ROOT = Path("/tmp/knotwork_demo")
BANNER = (
    "Live Interactive Sandbox (Offline Mock only · capped at 10 items/block · ephemeral sandbox "
    "storage, isolated per browser session)"
)
BYOK_BANNER = (
    "Live Interactive Sandbox (Offline Mock, or a Small Live BYOK Test of up to 5 items with your "
    "own key · ephemeral sandbox storage, isolated per browser session)"
)
SERVER_LIVE_BANNER = (
    "Live Interactive Sandbox (Offline Mock, or a capped Live Demo Run of up to 5 items on our "
    "demo key · ephemeral sandbox storage, isolated per browser session)"
)
PRIVACY_NOTE = "Key stays in browser session RAM only · never logged or saved"
#: the only models a Live Demo Run may call, at most `ServerLiveLimits.max_models` per run. Each
#: one has a price in `knotwork.arena.catalog.CURATED`; no Opus-class model (one run could use
#: most of the per-run cap).
SERVER_LIVE_MODELS = (
    "openai/gpt-5.4",
    "google/gemini-3.8-flash",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "anthropic/claude-sonnet-5.5",
)
# nvidia/nemotron-3.5-super-vl was in this list and is priced in the catalog, but on the live test
# (2026-12-18) it answered with an empty reply in 2 of 2 runs, so a judge never sees it here
#: the three models the live demo preset picks (same as `knotwork.arena.catalog.DEFAULT_MODELS`)
SERVER_LIVE_PRESET_MODELS = SERVER_LIVE_MODELS[:3]
OFFLINE_MODE = "mock"
_DEMO_SESSION_ID: ContextVar[str | None] = ContextVar("_knotwork_demo_session_id", default=None)


@dataclass(frozen=True)
class Limits:
    batch_items: int = 10
    block_items: int = 10
    max_blocks: int = 3
    max_repeats: int = 3
    spend_cap_usd: float = 1.00


DEMO_LIMITS = Limits()


@dataclass(frozen=True)
class ByokLimits:
    """Server-side caps of a Small Live BYOK Test in the public demo."""

    total_items: int = 5
    max_blocks: int = 1
    max_repeats: int = 1
    spend_cap_usd: float = 0.50


BYOK_LIMITS = ByokLimits()


@dataclass(frozen=True)
class ServerLiveLimits:
    """Server-side caps of one Live Demo Run on the server's key in the public demo."""

    total_items: int = 5
    max_blocks: int = 1
    max_repeats: int = 1
    max_models: int = 3
    spend_cap_usd: float = 0.50
    max_tokens: int = 512
    max_concurrency: int = 2


SERVER_LIVE_LIMITS = ServerLiveLimits()


class SandboxViolation(ValueError):
    """A path outside the demo sandbox."""


def is_public_demo() -> bool:
    return os.environ.get(ENV) == "1"


def server_live_allowed() -> bool:
    """Whether the public demo offers a Live Demo Run on the server's key (both variables "1")."""
    return is_public_demo() and os.environ.get(SERVER_LIVE_ENV) == "1"


def byok_allowed() -> bool:
    """Whether the public demo offers a Small Live BYOK Test (both variables exactly "1"). The
    server-live tier replaces it: never both, so a visitor never sees a key field there."""
    return is_public_demo() and os.environ.get(BYOK_ENV) == "1" and not server_live_allowed()


def live_allowed() -> bool:
    """Whether the public demo offers any live tier."""
    return byok_allowed() or server_live_allowed()


def banner() -> str:
    if server_live_allowed():
        return SERVER_LIVE_BANNER
    return BYOK_BANNER if byok_allowed() else BANNER


def limits() -> Limits | None:
    """The demo caps, or None (no caps) outside the public demo."""
    return DEMO_LIMITS if is_public_demo() else None


def cap(value: int, ceiling: int) -> int:
    """`value` clipped to `ceiling` in the public demo; unchanged otherwise."""
    return min(value, ceiling) if is_public_demo() else value


def _validate_session_id(sid: str | None) -> str | None:
    if sid is None:
        return None
    if not isinstance(sid, str) or not SESSION_ID_RE.match(sid):
        raise ValueError(f"invalid demo session id: {sid!r}")
    return sid


def set_demo_session_id(sid: str | None) -> None:
    """Bind the current execution context to a validated demo session id (or None to clear)."""
    _DEMO_SESSION_ID.set(_validate_session_id(sid))


def get_demo_session_id() -> str | None:
    """Active demo session id from the ContextVar, falling back to `KNOTWORK_DEMO_SESSION_ID`."""
    sid = _DEMO_SESSION_ID.get()
    if sid is not None:
        return sid
    raw = os.environ.get(SESSION_ENV, "").strip()
    return _validate_session_id(raw) if raw else None


def base_sandbox_root(root: Path | None = None) -> Path:
    """The shared demo sandbox base folder (created)."""
    path = (root or SANDBOX_ROOT).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def sandbox_root(root: Path | None = None) -> Path:
    """The active sandbox folder (per-session when public demo and a session id is active)."""
    base = base_sandbox_root(root)
    if is_public_demo():
        sid = get_demo_session_id()
        if sid is not None:
            path = (base / sid).resolve()
            path.mkdir(parents=True, exist_ok=True)
            return path
    return base


def prune_old_sessions(
    max_sessions: int = 15, keep_sid: str | None = None, root: Path | None = None
) -> int:
    """Remove oldest `s_*` session folders beyond `max_sessions`, never deleting `keep_sid`."""
    keep = _validate_session_id(keep_sid)
    base = base_sandbox_root(root)
    dirs = [p for p in base.iterdir() if p.is_dir() and SESSION_ID_RE.match(p.name)]
    cap_n = max(1, int(max_sessions))
    if len(dirs) <= cap_n:
        return 0
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    kept: list[Path] = []
    if keep is not None:
        kept.extend(p for p in dirs if p.name == keep)
    for p in dirs:
        if len(kept) >= cap_n:
            break
        if p not in kept:
            kept.append(p)
    kept_set = set(kept)
    removed = 0
    for p in dirs:
        if p not in kept_set:
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    return removed


def confine(path: str | Path, root: Path | None = None) -> Path:
    """In the public demo: the resolved path, which must lie inside the sandbox (relative paths are
    placed under it); raises SandboxViolation otherwise. Outside the demo: `Path(path)` unchanged."""
    if not is_public_demo():
        return Path(path)
    base = root.resolve() if root is not None else sandbox_root()
    raw = Path(str(path).strip()).expanduser()
    target = (raw if raw.is_absolute() else base / raw).resolve()
    if target != base and not target.is_relative_to(base):
        raise SandboxViolation(f"the public demo only reads and writes inside {base.as_posix()}/")
    return target


def path_problem(path: str | Path, root: Path | None = None) -> str | None:
    """A readable reason a path is refused in the demo, or None when it is fine."""
    try:
        confine(path, root)
    except SandboxViolation as exc:
        return str(exc).capitalize() + "."
    return None


def _strip_session_prefix(rel: str) -> str:
    parts = [p for p in rel.split("/") if p]
    if parts and SESSION_ID_RE.match(parts[0]):
        parts = parts[1:]
    return "/".join(parts)


def display_path(path: Path | str, root: Path | None = None) -> str:
    """Human-readable path for UI captions.

    Outside the public demo, returns repo-relative POSIX text (or the resolved path outside the
    repo). In the public demo, strips host/temp prefixes and per-session ids and formats sandbox
    paths as ``demo sandbox / <subpath>``, keeps committed ``samples/`` relative, and never
    discloses OS temp, user home paths, or session hashes.
    """
    from knotwork.render.canvas import REPO_ROOT

    repo = REPO_ROOT.resolve()
    raw = Path(path)
    if not is_public_demo():
        resolved = (raw if raw.is_absolute() else repo / raw).resolve()
        try:
            return resolved.relative_to(repo).as_posix()
        except ValueError:
            return str(resolved)
    session_base = root.resolve() if root is not None else sandbox_root()
    shared_base = root.resolve() if root is not None else base_sandbox_root()
    samples = (repo / "samples").resolve()
    if raw.is_absolute():
        resolved = raw.resolve()
    else:
        repo_candidate = (repo / raw).resolve()
        if repo_candidate == samples or repo_candidate.is_relative_to(samples):
            return repo_candidate.relative_to(repo).as_posix()
        resolved = (session_base / raw).resolve()
    if resolved in (session_base, shared_base):
        return "demo sandbox"
    if resolved.is_relative_to(session_base):
        rel = _strip_session_prefix(resolved.relative_to(session_base).as_posix())
        return f"demo sandbox / {rel}" if rel else "demo sandbox"
    if resolved.is_relative_to(shared_base):
        rel = _strip_session_prefix(resolved.relative_to(shared_base).as_posix())
        return f"demo sandbox / {rel}" if rel else "demo sandbox"
    if resolved == samples or resolved.is_relative_to(samples):
        return resolved.relative_to(repo).as_posix()
    return "demo sandbox"


def server_api_key(name: str = "OPENROUTER_API_KEY") -> str | None:
    """The server's own key from the environment. In the public demo: None, except the OpenRouter
    key in the server-live tier (environment only, never `.env`)."""
    if is_public_demo() and not (server_live_allowed() and name == "OPENROUTER_API_KEY"):
        return None
    return os.environ.get(name, "").strip() or None


def execution_modes(modes: dict[str, str]) -> dict[str, str]:
    """The Arena execution modes a visitor may pick: Offline Mock only in the public demo, unless
    the BYOK tier is on. Values are `mock` or a live provider (`live` / `openrouter` /
    `openai_compat`); anything other than `mock` counts as live. The server-live tier offers
    OpenRouter only, never a custom endpoint (the server's key must not travel elsewhere)."""
    if not is_public_demo() or byok_allowed():
        return dict(modes)
    if server_live_allowed():
        return {
            label: mode for label, mode in modes.items() if mode in (OFFLINE_MODE, "openrouter")
        }
    return {label: mode for label, mode in modes.items() if mode == OFFLINE_MODE}


def offline_only(cfg: Any) -> Any:
    """In the public demo, the session config forced to Offline Mock (server-side enforcement of
    what the UI hides) unless a live tier allows it; unchanged otherwise. The server-live tier
    keeps OpenRouter live runs only."""
    if byok_allowed():
        return cfg
    if server_live_allowed() and getattr(cfg, "provider", "openrouter") == "openrouter":
        return cfg
    if is_public_demo() and getattr(cfg, "mode", OFFLINE_MODE) != OFFLINE_MODE:
        return cfg.model_copy(update={"mode": OFFLINE_MODE})
    return cfg


def byok_problems(cfg: Any) -> list[str]:
    """Why a live session breaks the Small Live BYOK Test caps (empty list = fine)."""
    lim = BYOK_LIMITS
    problems = []
    if len(cfg.blocks) > lim.max_blocks:
        problems.append(f"A Small Live BYOK Test runs {lim.max_blocks} block.")
    if sum(b.n for b in cfg.blocks) > lim.total_items:
        problems.append(f"A Small Live BYOK Test runs at most {lim.total_items} items.")
    if cfg.repeats > lim.max_repeats:
        problems.append("A Small Live BYOK Test asks each item once (k = 1).")
    if cfg.spend_cap_usd > lim.spend_cap_usd:
        problems.append(f"A Small Live BYOK Test spend cap is at most ${lim.spend_cap_usd:.2f}.")
    if getattr(cfg, "provider", "openrouter") == "openai_compat":
        from knotwork.studio.ssrf_guard import validate_custom_base_url

        check = validate_custom_base_url(cfg.base_url, public_demo=True)
        if not check.ok:
            problems.append(f"Endpoint: {check.reason}")
    return problems


def server_live_problems(cfg: Any) -> list[str]:
    """Why a live session breaks the Live Demo Run caps (empty list = fine)."""
    lim = SERVER_LIVE_LIMITS
    problems = []
    if getattr(cfg, "provider", "openrouter") != "openrouter":
        problems.append("A Live Demo Run uses OpenRouter only.")
    if len(cfg.blocks) > lim.max_blocks:
        problems.append(f"A Live Demo Run runs {lim.max_blocks} block.")
    if sum(b.n for b in cfg.blocks) > lim.total_items:
        problems.append(f"A Live Demo Run runs at most {lim.total_items} items.")
    if cfg.repeats > lim.max_repeats:
        problems.append("A Live Demo Run asks each item once (k = 1).")
    if cfg.spend_cap_usd > lim.spend_cap_usd:
        problems.append(f"A Live Demo Run spend cap is at most ${lim.spend_cap_usd:.2f}.")
    if cfg.max_tokens > lim.max_tokens:
        problems.append(f"A Live Demo Run allows at most {lim.max_tokens} output tokens per call.")
    if cfg.max_concurrency > lim.max_concurrency:
        problems.append(f"A Live Demo Run makes at most {lim.max_concurrency} calls at once.")
    models = {m for b in cfg.blocks for m in cfg.models_for(b)}
    if any(len(cfg.models_for(b)) > lim.max_models for b in cfg.blocks):
        problems.append(f"A Live Demo Run asks at most {lim.max_models} models.")
    extra = sorted(models - set(SERVER_LIVE_MODELS))
    if extra:
        problems.append("A Live Demo Run uses only " + ", ".join(SERVER_LIVE_MODELS)
                        + f" (not {', '.join(extra)}).")  # fmt: skip
    return problems


def ai_brief_allowed() -> bool:
    """Whether the Report tab may call a model for the AI Executive Brief. Never in the
    server-live tier: the brief would run on the server's key outside `live_budget.admit`, the
    run limits and the model allowlist. Offline statistics still work there."""
    return not server_live_allowed()


def campaign_import_allowed() -> bool:
    """Whether Model Arena shows the `Import campaign.yaml` uploader (never in the public demo)."""
    return not is_public_demo()


def config_problems(cfg: Any, root: Path | None = None) -> list[str]:
    """Why an Arena SessionConfig breaks the demo limits (empty list = fine, always outside it)."""
    lim = limits()
    if lim is None:
        return []
    problems = []
    if getattr(cfg, "mode", OFFLINE_MODE) != OFFLINE_MODE:
        if server_live_allowed():
            problems += server_live_problems(cfg)
        elif byok_allowed():
            problems += byok_problems(cfg)
        else:
            problems.append("The sandbox runs Offline Mock only.")
    if len(cfg.blocks) > lim.max_blocks:
        problems.append(f"The sandbox runs at most {lim.max_blocks} blocks.")
    if any(b.n > lim.block_items for b in cfg.blocks):
        problems.append(f"The sandbox runs at most {lim.block_items} items per block.")
    if cfg.repeats > lim.max_repeats:
        problems.append(f"The sandbox allows at most k = {lim.max_repeats} repeats.")
    if cfg.spend_cap_usd > lim.spend_cap_usd:
        problems.append(f"The sandbox spend cap is at most ${lim.spend_cap_usd:.2f}.")
    for label, folder in (("Dataset folder", cfg.data_dir), ("Results folder", cfg.results_dir)):
        why = path_problem(folder, root)
        if why:
            problems.append(f"{label}: {why}")
    return problems


__all__ = [
    "BANNER", "BYOK_BANNER", "BYOK_ENV", "BYOK_LIMITS", "DEMO_LIMITS", "ENV", "OFFLINE_MODE",
    "PRIVACY_NOTE", "SANDBOX_ROOT", "SERVER_LIVE_BANNER", "SERVER_LIVE_ENV",
    "SERVER_LIVE_LIMITS", "SERVER_LIVE_MODELS", "SERVER_LIVE_PRESET_MODELS", "SESSION_ENV",
    "SESSION_ID_RE", "ByokLimits", "Limits", "SandboxViolation", "ServerLiveLimits",
    "ai_brief_allowed", "banner", "base_sandbox_root",
    "byok_allowed", "byok_problems", "campaign_import_allowed", "cap", "config_problems",
    "confine", "display_path", "execution_modes", "get_demo_session_id", "is_public_demo",
    "limits", "live_allowed", "offline_only", "path_problem", "prune_old_sessions",
    "sandbox_root", "server_api_key", "server_live_allowed", "server_live_problems",
    "set_demo_session_id",
]  # fmt: skip
