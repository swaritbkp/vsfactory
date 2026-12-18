"""The live twin test: one call per certified twin, replies written where the diagnosis card reads
them, the kernel's grader decides, and the demo limits hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from knotwork.arena import client, twin_test
from knotwork.pipeline.io import read_jsonl
from knotwork.render.canvas import REPO_ROOT
from knotwork.studio import present

KEY = "sk-or-v1-test-twins"


def _suite(n: int = 0) -> dict[str, Any]:
    data = json.loads((REPO_ROOT / "samples/demo_forensics/suites.json").read_text("utf-8"))
    suite: dict[str, Any] = data["suites"][n]
    return suite


def _answering(by_kind: dict[str, str], sent: list[dict[str, Any]]) -> httpx.MockTransport:
    """Replies chosen per twin: the text twin is the request without an image part."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        body = json.loads(request.content)
        sent.append(body)
        user = body["messages"][-1]["content"]
        if isinstance(user, str):
            kind = "text_ir_twin"
        else:
            text = next(p["text"] for p in user if p["type"] == "text")
            kind = next(k for k, q in sent_questions.items() if q == text)
        usage = {"prompt_tokens": 1200, "completion_tokens": 30, "cost": 0.001}
        reply = {"choices": [{"message": {"content": by_kind[kind]}}], "usage": usage}
        return httpx.Response(200, json=reply)

    sent_questions = {k: q for k, _, q in twin_test.twin_requests(_suite())}
    return httpx.MockTransport(handle)


def test_requests_cover_every_certified_twin_with_the_answer_line() -> None:
    reqs = twin_test.twin_requests(_suite())
    assert [k for k, _, _ in reqs] == list(twin_test.TWIN_KINDS)
    for kind, image, prompt in reqs:
        assert "ANSWER:" in prompt
        assert (image is None) == (kind == "text_ir_twin")
        assert image is None or image.is_file()


def test_quarantined_and_unavailable_twins_are_not_sent() -> None:
    suite = _suite()
    suite["twins"]["palette_swap"]["status"] = "quarantined"
    suite["twins"]["reasoning_step_down"] = {"status": "unavailable", "reason": "x"}
    assert [k for k, _, _ in twin_test.twin_requests(suite)] == ["perceptual_clean", "text_ir_twin"]


def test_a_model_that_reads_text_but_not_pictures_is_diagnosed_as_a_vision_failure(
    tmp_path: Path,
) -> None:
    suite, sent = _suite(), []
    wrong, right = "ANSWER: 1", f"ANSWER: {suite['twins']['text_ir_twin']['answer']['canonical']}"
    replies = {"perceptual_clean": wrong, "palette_swap": wrong, "reasoning_step_down": wrong,
               "text_ir_twin": right}  # fmt: skip
    got = twin_test.run(suite, "openai/gpt-5.4", KEY, tmp_path, transport=_answering(replies, sent))
    assert got.errors == [] and len(got.rows) == 4 and got.spend_usd == pytest.approx(0.004)
    budget = twin_test.MAX_TOKENS + client.REASONING_TOKENS
    assert all(b["max_tokens"] == budget and b["temperature"] == 0.0 for b in sent)
    recorded = present.load_twin_results(tmp_path)[suite["bundle_id"]]
    solved = present.grade_twins(suite, recorded)
    assert solved == {"perceptual_clean": False, "palette_swap": False,
                      "reasoning_step_down": False, "text_ir_twin": True}  # fmt: skip
    assert present.diagnose(solved)[0] == "Vision failure"


def test_claude_gets_a_reasoning_budget_not_reasoning_off(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    replies = dict.fromkeys(twin_test.TWIN_KINDS, "ANSWER: 3")
    twin_test.run(_suite(), "anthropic/claude-sonnet-5.5", KEY, tmp_path,
                  transport=_answering(replies, sent))  # fmt: skip
    assert sent and all(b["reasoning"]["max_tokens"] == client.REASONING_TOKENS for b in sent)
    assert not any("enabled" in b["reasoning"] for b in sent)
    gpt: list[dict[str, Any]] = []
    twin_test.run(_suite(), "openai/gpt-5.4", KEY, tmp_path, transport=_answering(replies, gpt))
    assert gpt and not any("reasoning" in b for b in gpt)


def test_rerun_replaces_this_item_and_keeps_the_others(tmp_path: Path) -> None:
    other = {"bundle_id": "kw-other", "kind": "palette_swap", "reply": "ANSWER: 9"}
    (tmp_path / "results.jsonl").write_text(json.dumps(other) + "\n", "utf-8")
    replies = dict.fromkeys(twin_test.TWIN_KINDS, "ANSWER: 1")
    for _ in range(2):
        twin_test.run(_suite(), "openai/gpt-5.4", KEY, tmp_path, transport=_answering(replies, []))
    rows = read_jsonl(tmp_path / "results.jsonl")
    assert [r for r in rows if r["bundle_id"] == "kw-other"] == [other]
    assert len([r for r in rows if r["bundle_id"] == _suite()["bundle_id"]]) == 4


def test_a_failed_call_leaves_that_twin_without_a_reply(tmp_path: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if isinstance(json.loads(request.content)["messages"][-1]["content"], str):
            return httpx.Response(500, text="upstream down")
        body = {"choices": [{"message": {"content": "ANSWER: 3"}}], "usage": {"cost": 0.001}}
        return httpx.Response(200, json=body)

    got = twin_test.run(
        _suite(), "openai/gpt-5.4", KEY, tmp_path, transport=httpx.MockTransport(handle)
    )
    assert len(got.rows) == 3 and len(got.errors) == 1 and got.errors[0].startswith("text_ir_twin")
    assert "text_ir_twin" not in present.load_twin_results(tmp_path)[_suite()["bundle_id"]]


def test_the_run_stops_before_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(twin_test, "RUN_CAP_USD", 0.0)
    got = twin_test.run(_suite(), "openai/gpt-5.4", KEY, tmp_path,
                        transport=httpx.MockTransport(lambda r: pytest.fail("no call expected")))  # fmt: skip
    assert got.rows == [] and got.skipped == list(twin_test.TWIN_KINDS)


def test_it_only_reaches_openrouter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from knotwork import net

    seen: list[tuple[str, str | None]] = []
    real = net.check
    monkeypatch.setattr(net, "check", lambda url, override=None, **kw: (seen.append((url, override)),
                                                                        real(url, override, **kw))[1])  # fmt: skip
    replies = dict.fromkeys(twin_test.TWIN_KINDS, "ANSWER: 3")
    twin_test.run(_suite(), "openai/gpt-5.4", KEY, tmp_path, transport=_answering(replies, []))
    assert seen and all(o == "openrouter" and "openrouter.ai" in u for u, o in seen)
