"""`KNOTWORK_DEMO_SERVER_LIVE=1`: a capped Live Demo Run on the server's own OpenRouter key in the
public demo. Caps and the model allowlist are enforced server-side, every launch passes the budget
and rate checks of `live_budget.admit`, and the key is never shown or written. Offline: OpenRouter's
spend counter is an `httpx.MockTransport` or a stub."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from arena_fixtures import config, make_dataset
from knotwork.arena import catalog, keys, planning, runner, storage
from knotwork.arena.schemas import BlockSpec
from knotwork.studio import demo_guard as G
from knotwork.studio import live_budget as B

KEY = "sk-or-v1-server-live-demo-key-0123456789"
PAGE_KEY = "sk-or-v1-something-the-page-sent-9876543210"
MODES = {"Offline Mock (No Key)": "mock", "Live · OpenRouter": "openrouter",
         "Live · Custom endpoint": "openai_compat"}  # fmt: skip


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv(G.ENV, "1")
    monkeypatch.setenv(G.SERVER_LIVE_ENV, "1")
    monkeypatch.delenv(G.BYOK_ENV, raising=False)
    monkeypatch.delenv(B.BUDGET_ENV, raising=False)
    monkeypatch.delenv(B.RUNS_ENV, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(G, "SANDBOX_ROOT", tmp_path / "knotwork_demo")
    return G.sandbox_root()


def _run(root: Path, **extra: Any) -> Any:
    blocks = extra.pop("blocks", None) or [
        BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=5, seed=0)
    ]
    extra.setdefault("default_models", list(G.SERVER_LIVE_MODELS))
    extra.setdefault("repeats", 1)
    extra.setdefault("spend_cap_usd", 0.5)
    return config(root, data_dir=root / "data", mode="live", blocks=blocks, **extra)


def _counter(
    usage: object, status: int = 200, seen: list[str] | None = None
) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request.headers.get("authorization", ""))
        assert str(request.url) == B.KEY_INFO_URL
        return httpx.Response(status, json={"data": {"usage": usage, "limit": 25.0}})

    return httpx.MockTransport(handle)


# ------------------------------------------------------------------ switches and caps
@pytest.mark.parametrize("value", [None, "0", "true", ""])
def test_server_live_needs_both_switches(
    live: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(G.SERVER_LIVE_ENV)
    else:
        monkeypatch.setenv(G.SERVER_LIVE_ENV, value)
    assert not G.server_live_allowed() and G.server_api_key() is None
    assert G.execution_modes(MODES) == {"Offline Mock (No Key)": "mock"}
    monkeypatch.setenv(G.SERVER_LIVE_ENV, "1")
    monkeypatch.delenv(G.ENV)
    assert not G.server_live_allowed()  # the switch alone (no public demo) changes nothing


def test_server_live_replaces_byok_and_offers_openrouter_only(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(G.BYOK_ENV, "1")
    assert G.server_live_allowed() and not G.byok_allowed() and G.live_allowed()
    assert G.banner() == G.SERVER_LIVE_BANNER
    assert G.execution_modes(MODES) == {"Offline Mock (No Key)": "mock",
                                        "Live · OpenRouter": "openrouter"}  # fmt: skip
    custom = _run(live, provider="openai_compat", base_url="https://example.com/v1")
    assert G.offline_only(custom).mode == "mock"  # the server key never goes to a custom host
    assert "A Live Demo Run uses OpenRouter only." in G.config_problems(custom)
    assert G.offline_only(_run(live)).mode == "live"


def test_server_live_caps_and_model_allowlist(live: Path) -> None:
    assert G.SERVER_LIVE_MODELS == catalog.DEFAULT_MODELS  # the allowlist tracks the defaults
    assert "google/gemini-3.6-flash" in G.SERVER_LIVE_MODELS  # 2.5 Flash is deprecated
    assert set(G.SERVER_LIVE_MODELS) <= set(catalog.curated().ids())  # priced offline
    assert G.config_problems(_run(live)) == []
    two = _run(live, blocks=[BlockSpec(block_id=f"b{i}", domain="tangle", preset="Clean", n=2,
                                       seed=0) for i in range(2)])  # fmt: skip
    six = _run(live, blocks=[BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=6,
                                       seed=0)])  # fmt: skip
    found = " ".join(G.config_problems(two) + G.config_problems(six))
    assert "1 block" in found and "at most 5 items" in found
    found = " ".join(G.config_problems(_run(live, repeats=2, spend_cap_usd=0.75)))
    assert "k = 1" in found and "$0.50" in found
    pricey = _run(live, default_models=["openai/gpt-5.4", "anthropic/claude-opus-4.5"])
    assert any("claude-opus" in p for p in G.config_problems(pricey))
    four = _run(live, blocks=[BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=5,
                                        seed=0, models=[*G.SERVER_LIVE_MODELS, "x/y"])])  # fmt: skip
    found = " ".join(G.config_problems(four))
    assert "at most 3 models" in found and "x/y" in found
    mock = config(live, data_dir=live / "data", blocks=[
        BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=10, seed=0)])  # fmt: skip
    assert G.config_problems(mock) == []  # Offline Mock keeps the ordinary demo caps


def test_server_key_comes_from_the_environment_only(
    live: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("OPENROUTER_API_KEY=sk-or-v1-from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("KNOTWORK_CUSTOM_API_KEY", "sk-custom-endpoint-key")
    assert G.server_api_key() == KEY
    assert G.server_api_key("KNOTWORK_CUSTOM_API_KEY") is None  # only the OpenRouter key
    assert keys.detect(dotenv) == (None, "")  # nothing on the page path reads .env or the env
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert G.server_api_key() is None


# ------------------------------------------------------------------ budget and rate limits
def test_admit_reads_openrouters_counter_and_records_the_run(live: Path) -> None:
    seen: list[str] = []
    assert B.admit("s_aaaaaaaa", KEY, 0.5, live, now=1000.0,
                   transport=_counter(3.2, seen=seen)) is None  # fmt: skip
    assert seen == [f"Bearer {KEY}"]
    text = (live / B.LEDGER).read_text("utf-8")
    assert json.loads(text) == {"sid": "s_aaaaaaaa", "t": 1000.0} and KEY not in text


@pytest.mark.parametrize("usage", [19.5, 19.51, 25.0])
def test_admit_closes_live_runs_when_the_budget_is_used_up(live: Path, usage: float) -> None:
    allowed = usage + 0.5 <= B.DEFAULT_BUDGET_USD
    found = B.admit("s_aaaaaaaa", KEY, 0.5, live, now=1000.0, transport=_counter(usage))
    assert (found is None) == allowed
    if not allowed:
        assert found == B.REFUSED_BUDGET.format(budget=20.0) and "Offline Mock" in found
        assert not (live / B.LEDGER).exists()  # a refusal records nothing


@pytest.mark.parametrize(("usage", "status"), [(1.0, 401), (1.0, 500), ("1.0", 200),
                                               (None, 200), (-1, 200), (True, 200)])  # fmt: skip
def test_admit_fails_closed_when_the_counter_cannot_be_read(
    live: Path, usage: object, status: int
) -> None:
    found = B.admit("s_aaaaaaaa", KEY, 0.5, live, now=1.0, transport=_counter(usage, status))
    assert found == B.REFUSED_UNKNOWN


def test_admit_fails_closed_without_a_transport_under_a_deny_policy(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object, **__: object) -> object:
        raise B.net.NetworkPolicyError("blocked in tests")

    monkeypatch.setattr(B.net, "get_json", refuse)
    assert B.key_usage(KEY) is None
    assert B.admit("s_aaaaaaaa", KEY, 0.5, live) == B.REFUSED_UNKNOWN


def test_admit_rate_limits_per_session_and_per_server(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counter = _counter(0.0)
    for k in range(B.SESSION_RUNS_PER_HOUR):
        assert B.admit("s_aaaaaaaa", KEY, 0.5, live, now=100.0 + k, transport=counter) is None
    found = B.admit("s_aaaaaaaa", KEY, 0.5, live, now=200.0, transport=counter)
    assert found == B.REFUSED_RATE_SESSION.format(n=B.SESSION_RUNS_PER_HOUR)
    assert B.admit("s_bbbbbbbb", KEY, 0.5, live, now=200.0, transport=counter) is None
    later = 200.0 + B.WINDOW_S + 1  # every earlier run has left the window
    assert B.admit("s_aaaaaaaa", KEY, 0.5, live, now=later, transport=counter) is None
    monkeypatch.setenv(B.RUNS_ENV, "2")
    assert B.admit("s_cccccccc", KEY, 0.5, live, now=later, transport=counter) is None
    found = B.admit("s_dddddddd", KEY, 0.5, live, now=later, transport=counter)
    assert found == B.REFUSED_RATE_SERVER.format(n=2)


def test_budget_and_rate_settings_fall_back_on_bad_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(B.BUDGET_ENV, "5")
    monkeypatch.setenv(B.RUNS_ENV, "4")
    assert B.budget_usd() == 5.0 and B.runs_per_hour() == 4
    for budget, runs in (("lots", "many"), ("-1", "0")):
        monkeypatch.setenv(B.BUDGET_ENV, budget)
        monkeypatch.setenv(B.RUNS_ENV, runs)
        assert B.budget_usd() == B.DEFAULT_BUDGET_USD
        assert B.runs_per_hour() == B.DEFAULT_RUNS_PER_HOUR


# ------------------------------------------------------------------ launch path
class _Launched:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        self.calls.append((*args, kwargs))
        return "process"


def _launcher(monkeypatch: pytest.MonkeyPatch, usage: float | None) -> _Launched:
    data = G.sandbox_root() / "data"
    if not data.exists():
        make_dataset(data, {"b1": ("tangle", "Clean", 5)})
    launched = _Launched()
    monkeypatch.setattr(runner, "launch", launched)
    monkeypatch.setattr(B, "key_usage", lambda key, transport=None: usage)
    return launched


def test_start_uses_the_server_key_never_the_pages(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched = _launcher(monkeypatch, 1.0)
    problems, process = planning.start(_run(live), storage.Workspace(live / "ws"), None,
                                       PAGE_KEY)  # fmt: skip
    assert problems == [] and process == "process"
    (_results, is_live, key), kwargs = launched.calls[0][:3], launched.calls[0][3]
    assert is_live and key == KEY and kwargs["provider"] == "openrouter"
    files = " ".join(p.read_text("utf-8", "ignore") for p in live.rglob("*") if p.is_file())
    assert KEY not in files and PAGE_KEY not in files


@pytest.mark.parametrize("usage", [19.9, None])
def test_start_refused_by_the_budget_launches_nothing(
    live: Path, monkeypatch: pytest.MonkeyPatch, usage: float | None
) -> None:
    launched = _launcher(monkeypatch, usage)
    problems, process = planning.start(_run(live), storage.Workspace(live / "ws"), None, None)
    assert process is None and launched.calls == []
    assert problems == [B.REFUSED_BUDGET.format(budget=20.0) if usage else B.REFUSED_UNKNOWN]


def test_start_without_a_server_key_is_refused(live: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched = _launcher(monkeypatch, 0.0)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    problems, process = planning.start(_run(live), storage.Workspace(live / "ws"), None, PAGE_KEY)
    assert process is None and launched.calls == [] and problems


def test_start_of_an_over_cap_run_is_refused_before_the_budget_check(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched = _launcher(monkeypatch, 0.0)
    problems, process = planning.start(_run(live, repeats=3), storage.Workspace(live / "ws"),
                                       None, None)  # fmt: skip
    assert process is None and launched.calls == [] and "k = 1" in " ".join(problems)
    assert not (G.base_sandbox_root() / B.LEDGER).exists()


def test_mock_runs_skip_the_budget_check(live: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched = _launcher(monkeypatch, None)  # an unreadable counter must not block mock runs
    mock = config(live, data_dir=live / "data", blocks=[
        BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=5, seed=0)])  # fmt: skip
    problems, process = planning.start(mock, storage.Workspace(live / "ws"), None, None)
    assert problems == [] and process == "process" and launched.calls[0][1] is False


def test_resume_of_a_live_run_passes_the_same_checks(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _run(live)
    storage.write_session(cfg)
    results = storage.resolve(cfg.results_dir)
    launched = _launcher(monkeypatch, 25.0)
    problems, process = planning.resume(results, storage.Workspace(live / "ws"), PAGE_KEY)
    assert process is None and launched.calls == [] and "used up" in problems[0]
    launched = _launcher(monkeypatch, 0.0)
    problems, process = planning.resume(results, storage.Workspace(live / "ws"), PAGE_KEY)
    assert problems == [] and launched.calls[0][2] == KEY


# ------------------------------------------------------------------ page
def test_server_live_arena_page_has_no_key_field_and_a_working_preset(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(storage.ROOT_ENV, str(live / "arena"))
    monkeypatch.setenv("KNOTWORK_NETWORK", "deny")
    repo = Path(__file__).resolve().parents[2]
    app = AppTest.from_file(str(repo / "apps" / "inspector.py"), default_timeout=120).run()
    app.switch_page("app_pages/arena.py").run()
    assert not app.exception, app.exception
    assert any(G.SERVER_LIVE_BANNER in i.value for i in app.info)
    app.button_group(key="arena_home_view").set_value("New Session").run()
    mode = next(s for s in app.get("button_group") if "Offline Mock (No Key)" in str(s.proto))
    assert "Live · OpenRouter" in str(mode.proto)
    assert "Live · Custom endpoint" not in str(mode.proto)
    mode.set_value("Live · OpenRouter").run()
    assert not app.exception, app.exception
    assert any("Live Demo Run" in i.value for i in app.info)
    assert not [t for t in app.text_input if "API key" in t.label]
    assert not [b for b in app.get("badge") if "Key loaded" in str(b.proto)]
    app.button(key="ar_live_preset").click().run()
    assert not app.exception, app.exception
    ss = app.session_state
    assert ss["ar_models"] == list(G.SERVER_LIVE_MODELS) and ss["ar_repeats"] == 1
    assert ss["ar_cap"] == 0.5 and [b["n"] for b in ss["ar_blocks"]] == [5]
    block = ss["ar_blocks"][0]
    assert (block["domain"], block["preset"], block["seed"]) == ("rack_patch", "Clean", 2611)
    assert not [w for w in app.warning if "Live Demo Run" in w.value or "API key" in w.value]
    files = " ".join(p.read_text("utf-8", "ignore") for p in live.rglob("*") if p.is_file()
                     and p.suffix in (".json", ".jsonl", ".yaml", ".log"))  # fmt: skip
    assert KEY not in files
