"""Claude via OpenRouter is asked not to think, so a small max_tokens still yields an answer."""

from __future__ import annotations

from knotwork.arena import client


def _ep() -> client.Endpoint:
    return client.Endpoint("openrouter", client.OPENROUTER_ENDPOINT, "k", "openrouter.ai")


def test_claude_thinking_is_switched_off_on_openrouter() -> None:
    out = client.body(_ep(), "anthropic/claude-sonnet-5.5", [], 0.0, 512)
    assert out["reasoning"] == {"enabled": False} and out["max_tokens"] == 512


def test_other_models_are_sent_unchanged() -> None:
    for model in ("openai/gpt-5.4", "nvidia/nemotron-3.5-super-vl", "google/gemini-3.8-flash"):
        assert "reasoning" not in client.body(_ep(), model, [], 0.0, 512)
