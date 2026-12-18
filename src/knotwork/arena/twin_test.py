"""Ask the model that failed an item its Diagnostic Twin questions, from the Forensics page.

A failed Arena item becomes a suite of certified twins (`arena.forensics.build_suite`). This module
sends each usable twin to the same model, one call per twin (at most four), and writes the replies
to `<suite dir>/results.jsonl` as `{bundle_id, kind, model, reply, cost_usd}` rows: the file
`present.load_twin_results` already reads, so the diagnosis card shows the verdict with no other
change. The model's answers are graded by the kernel's `grade_prediction` against each twin's own
certified answer, never by this module.

Calls follow the live demo's limits: temperature 0, `MAX_TOKENS` output tokens, Claude's thinking
off (`client.body`), and the run stops before a call that could pass `RUN_CAP_USD`. The request is
started by a person's click, so it passes `policy_override="openrouter"`, like the AI brief and
Test Endpoint: it can reach OpenRouter and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from knotwork.arena import catalog, client
from knotwork.bench.prompts import image_png, messages, with_format
from knotwork.pipeline.io import append_jsonl, read_jsonl
from knotwork.render.canvas import REPO_ROOT

TWIN_KINDS = ("perceptual_clean", "palette_swap", "reasoning_step_down", "text_ir_twin")
MAX_TOKENS = 512
TEMPERATURE = 0.0
#: at most four calls (each may also spend `client.REASONING_TOKENS` on reasoning); under a Live
#: Demo Run's own $0.50 cap
RUN_CAP_USD = 0.15
EST_PROMPT_TOKENS = 1300
TEXT_SYSTEM = (
    "You are taking a reasoning test. Answer from the description only. "
    "End your reply with a single line 'ANSWER: <answer>'."
)


@dataclass
class TwinRun:
    """What one click did: the rows written, the spend, and any call that failed."""

    model: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    spend_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def failed_model(suite: dict[str, Any]) -> str | None:
    """The model whose wrong reply the suite was built from (Arena suites hold exactly one)."""
    replies = suite.get("replies") or {}
    return next(iter(replies), None)


def twin_requests(suite: dict[str, Any]) -> list[tuple[str, Path | None, str]]:
    """(kind, image or None for the text twin, prompt with its answer-format line) for every twin
    that has a certified answer. Quarantined or unavailable twins are left out."""
    out: list[tuple[str, Path | None, str]] = []
    for kind in TWIN_KINDS:
        twin = suite.get("twins", {}).get(kind) or {}
        answer_type = str((twin.get("answer") or {}).get("type") or "label")
        image = _image(twin.get("image"))
        if twin.get("status") == "certified" and image and twin.get("question"):
            out.append((kind, image, with_format(twin["question"], answer_type)))
        elif twin.get("status") == "text" and twin.get("prompt"):
            out.append((kind, None, with_format(twin["prompt"], answer_type)))
    return out


def _image(text: str | None) -> Path | None:
    """Arena suites store absolute paths; the committed sample stores repository-relative ones."""
    if not text:
        return None
    path = Path(text) if Path(text).is_absolute() else REPO_ROOT / text
    return path if path.is_file() else None


def _messages(image: Path | None, prompt: str) -> list[dict[str, Any]]:
    if image is None:
        return [{"role": "system", "content": TEXT_SYSTEM}, {"role": "user", "content": prompt}]
    return messages(image_png(image), prompt)


def _estimate(model: str) -> float:
    p, c = catalog.prices(model)
    return (EST_PROMPT_TOKENS * p + (MAX_TOKENS + client.REASONING_TOKENS) * c) * 1.25


def run(
    suite: dict[str, Any],
    model: str,
    key: str,
    out_dir: Path,
    transport: Any = None,
) -> TwinRun:
    """Send each twin to `model` once and record the replies beside the suite. Never raises for
    an HTTP or network failure: a failed call is reported in `errors` and its twin keeps no reply.
    Rows already written for other items are kept; this item's rows are replaced."""
    endpoint = client.endpoint_for("openrouter", "", key)
    result = TwinRun(model)
    for kind, image, prompt in twin_requests(suite):
        if result.spend_usd + _estimate(model) > RUN_CAP_USD:
            result.skipped.append(kind)
            continue
        payload = client.body(endpoint, model, _messages(image, prompt), TEMPERATURE, MAX_TOKENS)
        status, data, error = client.post(
            endpoint, payload, transport, policy_override="openrouter"
        )
        if status != 200 or not isinstance(data, dict):
            result.errors.append(f"{kind}: {error or f'HTTP {status}'}"[:200])
            continue
        text, pt, ct, cost = client.reply_text(data)
        p, c = catalog.prices(model)
        usd = cost if cost is not None else pt * p + ct * c
        result.spend_usd = round(result.spend_usd + usd, 8)
        result.rows.append({"bundle_id": suite["bundle_id"], "kind": kind, "model": model,
                            "reply": text, "cost_usd": round(usd, 8)})  # fmt: skip
    _save(out_dir, suite["bundle_id"], result.rows)
    return result


def _save(out_dir: Path, bundle_id: str, rows: list[dict[str, Any]]) -> None:
    path = out_dir / "results.jsonl"
    kept = [r for r in read_jsonl(path) if str(r.get("bundle_id")) != bundle_id]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.unlink(missing_ok=True)
    append_jsonl(tmp, [*kept, *rows])
    tmp.replace(path)
