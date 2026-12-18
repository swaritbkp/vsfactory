"""Thinking models get their own reasoning budget on OpenRouter, so a 512-token answer is never
spent on reasoning (seen live: empty replies from claude-sonnet-5.5 and gemini-3.8-flash, and a
400 "Reasoning is mandatory" when reasoning was switched off)."""

from __future__ import annotations

import pytest

from knotwork.arena import client


def _ep(provider: str = "openrouter") -> client.Endpoint:
    url = (
        client.OPENROUTER_ENDPOINT
        if provider == "openrouter"
        else "https://x.test/v1/chat/completions"
    )
    return client.Endpoint(
        provider, url, "k", "openrouter.ai" if provider == "openrouter" else "x.test"
    )


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash"])
def test_thinking_models_get_their_own_reasoning_budget(model: str) -> None:
    out = client.body(_ep(), model, [], 0.0, 512)
    assert out["reasoning"] == {"max_tokens": client.REASONING_TOKENS, "exclude": True}
    assert out["max_tokens"] == 512 + client.REASONING_TOKENS


@pytest.mark.parametrize(
    "model", ["openai/gpt-5.4", "nvidia/nemotron-3.5-super-vl", "qwen/qwen3-vl-235b-a22b-instruct"]
)
def test_other_models_get_headroom_but_no_reasoning_setting(model: str) -> None:
    """A reasoning budget made GPT-5.4 reason harder and answer empty, so it is not sent one."""
    out = client.body(_ep(), model, [], 0.0, 512)
    assert "reasoning" not in out and out["max_tokens"] == 512 + client.REASONING_TOKENS


def test_other_providers_are_sent_unchanged() -> None:
    out = client.body(_ep("openai_compat"), "my-model", [], 0.0, 512)
    assert "reasoning" not in out and out["max_tokens"] == 512
