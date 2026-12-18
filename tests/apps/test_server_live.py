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
    extra.setdefault("default_models", list(G.SERVER_LIVE_PRESET_MODELS))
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
    assert G.SERVER_LIVE_PRESET_MODELS == catalog.DEFAULT_MODELS  # the preset tracks the defaults
    assert "google/gemini-3.8-flash" in G.SERVER_LIVE_MODELS  # 2.5 Flash is deprecated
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
                                        seed=0, models=[*G.SERVER_LIVE_PRESET_MODELS, "x/y"])])  # fmt: skip
    found = " ".join(G.config_problems(four))
    assert "at most 3 models" in found and "x/y" in found
    mock = config(live, data_dir=live / "data", blocks=[
        BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=10, seed=0)])  # fmt: skip
    assert G.config_problems(mock) == []  # Offline Mock keeps the ordinary demo caps


def test_wider_allowlist_is_priced_capped_and_has_no_opus_class_model(live: Path) -> None:
    assert 4 <= len(G.SERVER_LIVE_MODELS) <= 6
    assert len(set(G.SERVER_LIVE_MODELS)) == len(G.SERVER_LIVE_MODELS)
    assert "anthropic/claude-sonnet-5.5" in G.SERVER_LIVE_MODELS
    assert "nvidia/nemotron-3.5-super-vl" not in G.SERVER_LIVE_MODELS  # empty replies live
    curated = {m.id for m in catalog.CURATED}
    assert set(G.SERVER_LIVE_MODELS) <= curated  # a real price, never the cautious default
    assert not [m for m in G.SERVER_LIVE_MODELS if "opus" in m or m.endswith(":free")]
    # the worst 3-model pick still fits many times inside the per-run cap at the estimate
    worst = sorted((planning.call_estimate(m, catalog.curated(), 512)
                    for m in G.SERVER_LIVE_MODELS), reverse=True)[:3]  # fmt: skip
    assert sum(worst) * G.SERVER_LIVE_LIMITS.total_items < G.SERVER_LIVE_LIMITS.spend_cap_usd
    picks = ["anthropic/claude-sonnet-5.5", "google/gemini-3.8-flash", "openai/gpt-5.4"]
    assert G.config_problems(_run(live, default_models=picks)) == []
    found = " ".join(G.config_problems(_run(live, default_models=list(G.SERVER_LIVE_MODELS[:4]))))
    assert "at most 3 models" in found


def test_server_live_caps_output_tokens_and_concurrency(live: Path) -> None:
    assert G.config_problems(_run(live, max_tokens=512, max_concurrency=2)) == []
    found = " ".join(G.config_problems(_run(live, max_tokens=8192, max_concurrency=8)))
    assert "512 output tokens" in found and "2 calls at once" in found
    resumed = planning.resume  # the same checks guard resume and retry (config_problems)
    assert resumed is not None


def test_ai_brief_never_runs_on_the_server_key(live: Path) -> None:
    from knotwork.arena import report

    assert not G.ai_brief_allowed()

    def refuse(_: httpx.Request) -> httpx.Response:
        raise AssertionError("the brief must not reach OpenRouter in the server-live tier")

    with pytest.raises(PermissionError):
        report.ai_brief({}, "openai/gpt-5.4", KEY, transport=httpx.MockTransport(refuse))


def test_ai_brief_still_runs_outside_the_server_live_tier(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(G.SERVER_LIVE_ENV)
    assert G.ai_brief_allowed()
    monkeypatch.delenv(G.ENV)
    assert G.ai_brief_allowed()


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
    assert json.loads(text) == {"cap": 0.5, "sid": "s_aaaaaaaa", "t": 1000.0} and KEY not in text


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


def test_admit_reserves_runs_still_in_flight(live: Path) -> None:
    """OpenRouter's counter does not move while admitted runs are still running, so each one holds
    its full cap: near the budget, parallel launches are refused instead of failing midway."""
    counter = _counter(18.6)  # the counter stays put: nothing has been billed yet
    assert B.admit("s_aaaaaaaa", KEY, 0.5, live, now=1000.0, transport=counter) is None  # 19.1
    assert B.admit("s_bbbbbbbb", KEY, 0.5, live, now=1001.0, transport=counter) is None  # 19.6
    found = B.admit("s_cccccccc", KEY, 0.5, live, now=1002.0, transport=counter)  # would be 20.1
    assert found == B.REFUSED_BUDGET.format(budget=20.0)
    later = 1001.0 + B.RESERVE_S + 1  # both reservations have expired
    assert B.admit("s_cccccccc", KEY, 0.5, live, now=later, transport=counter) is None


def test_parallel_admits_never_overbook_the_budget(live: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    counter = _counter(18.0)  # room for exactly 4 runs of $0.50
    sids = [f"s_{k:08x}" for k in range(10)]
    with ThreadPoolExecutor(10) as pool:
        found = list(pool.map(lambda sid: B.admit(sid, KEY, 0.5, live, now=1000.0,
                                                  transport=counter), sids))  # fmt: skip
    assert sum(f is None for f in found) == 4
    assert all(f == B.REFUSED_BUDGET.format(budget=20.0) for f in found if f is not None)


def test_ledger_rows_without_a_cap_still_count_for_rates(live: Path) -> None:
    (live / B.LEDGER).write_text('{"sid": "s_aaaaaaaa", "t": 990.0}\n', "utf-8")  # older format
    counter = _counter(0.0)
    assert B.admit("s_aaaaaaaa", KEY, 0.5, live, now=1000.0, transport=counter) is None
    rows = [json.loads(x) for x in (live / B.LEDGER).read_text("utf-8").splitlines()]
    assert [r.get("cap", 0.0) for r in rows] == [0.0, 0.5]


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
    assert ss["ar_models"] == list(G.SERVER_LIVE_PRESET_MODELS) and ss["ar_repeats"] == 1
    assert ss["ar_cap"] == 0.5 and [b["n"] for b in ss["ar_blocks"]] == [5]
    block = ss["ar_blocks"][0]
    assert (block["domain"], block["preset"], block["seed"]) == ("rack_patch", "Clean", 2611)
    assert not [w for w in app.warning if "Live Demo Run" in w.value or "API key" in w.value]
    files = " ".join(p.read_text("utf-8", "ignore") for p in live.rglob("*") if p.is_file()
                     and p.suffix in (".json", ".jsonl", ".yaml", ".log"))  # fmt: skip
    assert KEY not in files


# ------------------------------------------------------------------ runner and report tab
def _charging(cost: float, calls: list[str]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        calls.append(json.loads(request.content)["model"])
        body = {
            "choices": [{"message": {"content": "ANSWER: 1"}}],
            "usage": {"prompt_tokens": 1300, "completion_tokens": 40, "cost": cost},
        }
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handle)


def test_runner_really_stops_at_the_live_demo_cap(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real Runner on a Live Demo Run config (5 items x 3 models, $0.50): calls that each cost
    $0.07 would total $1.05, so the run must stop with state budget_stop at or under $0.50."""
    monkeypatch.setenv("KNOTWORK_NETWORK", "openrouter")
    make_dataset(live / "data", {"b1": ("tangle", "Clean", 5)})
    cfg = _run(live, max_concurrency=1)
    assert G.config_problems(cfg) == []
    results = storage.resolve(cfg.results_dir)
    storage.write_session(cfg)
    calls: list[str] = []
    r = runner.Runner(cfg, results, sleep=lambda s: None, transport=_charging(0.07, calls))
    assert r.run() == 0
    assert r.status.state == "budget_stop"
    spent = sum(t.cost_usd for t in storage.load_trials(results).values())
    assert 0 < spent <= G.SERVER_LIVE_LIMITS.spend_cap_usd
    assert len(calls) < cfg.total_trials


def test_a_timed_out_call_is_counted_and_kept_through_retry(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout may still be billed upstream: the failed trial carries the estimate, and Retry
    keeps it in the spend instead of dropping it."""
    monkeypatch.setenv("KNOTWORK_NETWORK", "openrouter")
    make_dataset(live / "data", {"b1": ("tangle", "Clean", 1)})
    blocks = [BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=1, seed=0)]
    cfg = _run(live, blocks=blocks, default_models=["openai/gpt-5.4"])
    results = storage.resolve(cfg.results_dir)
    storage.write_session(cfg)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    r = runner.Runner(cfg, results, sleep=lambda s: None, transport=httpx.MockTransport(timeout))
    assert r.run() == 0
    (failed,) = storage.load_trials(results).values()
    estimate = r._estimate("openai/gpt-5.4")
    assert failed.status == "api_error" and failed.cost_usd == pytest.approx(
        estimate * (runner.MAX_RETRIES + 1)
    )
    assert storage.read_status(results).spend_usd == pytest.approx(failed.cost_usd, abs=1e-6)
    retry = runner.Runner(cfg, results, sleep=lambda s: None, retry_failed=True,
                          transport=_charging(0.002, []))  # fmt: skip
    assert retry.run() == 0
    (done,) = storage.load_trials(results).values()
    assert done.status == "ok" and done.cost_usd == pytest.approx(failed.cost_usd + 0.002)


def test_an_http_error_reply_is_not_counted_as_spend(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KNOTWORK_NETWORK", "openrouter")
    make_dataset(live / "data", {"b1": ("tangle", "Clean", 1)})
    blocks = [BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=1, seed=0)]
    cfg = _run(live, blocks=blocks, default_models=["openai/gpt-5.4"])
    results = storage.resolve(cfg.results_dir)
    storage.write_session(cfg)
    refuse = httpx.MockTransport(lambda r: httpx.Response(400, json={"error": "bad request"}))
    assert runner.Runner(cfg, results, sleep=lambda s: None, transport=refuse).run() == 0
    (failed,) = storage.load_trials(results).values()
    assert failed.status == "api_error" and failed.cost_usd == 0.0


def test_report_tab_gives_the_brief_no_key_in_server_live_mode(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Report tab of a finished Offline Mock session in the server-live demo: the AI
    Executive Brief and its model picker are disabled (no key), and Generate report still writes
    the offline statistics without any call to OpenRouter."""
    from streamlit.testing.v1 import AppTest

    sid = "s_0123abcd"  # the browser session the page will use, so it sees this session
    G.set_demo_session_id(sid)
    root = storage.workspace_root()
    monkeypatch.delenv(storage.ROOT_ENV, raising=False)
    monkeypatch.setenv("KNOTWORK_NETWORK", "deny")
    make_dataset(root / "data", {"b1": ("tangle", "Clean", 5)})
    cfg = config(root, blocks=[BlockSpec(block_id="b1", domain="tangle", preset="Clean", n=5,
                                         seed=0)])  # fmt: skip
    storage.write_session(cfg)
    runner.Runner(cfg, storage.resolve(cfg.results_dir), sleep=lambda s: None).run()
    storage.Workspace().register(cfg)

    def no_brief(*_: object, **__: object) -> str:
        raise AssertionError("ai_brief must not be called in the server-live tier")

    from knotwork.arena import report

    monkeypatch.setattr(report, "ai_brief", no_brief)
    repo = Path(__file__).resolve().parents[2]
    app = AppTest.from_file(str(repo / "apps" / "inspector.py"), default_timeout=120)
    app.session_state["_knotwork_demo_sid"] = sid
    app.session_state["_knotwork_demo_pruned"] = True
    app.run()
    app.switch_page("app_pages/arena.py").run()
    G.set_demo_session_id(None)
    next(b for b in app.sidebar.button if b.label == cfg.session_name).click().run()
    assert not app.exception, app.exception
    assert app.session_state["ar_selected"] == cfg.slug
    assert app.checkbox(key="ar_brief").disabled
    assert app.selectbox(key="ar_brief_model").disabled
    assert any("AI Executive Brief is off" in c.value for c in app.caption)
    app.button(key="ar_report_go").click().run()
    assert not app.exception, app.exception
    assert (storage.resolve(cfg.results_dir) / "reports" / "report.html").is_file()


REPO = Path(__file__).resolve().parents[2]
TWIN_SID = "s_0123abcd"


def _arena_suite(model: str) -> tuple[Path, dict[str, Any]]:
    """A Forensics folder as Arena's Send failure writes it, inside the demo session's sandbox,
    built from the committed sample's real certified twins."""
    import shutil

    G.set_demo_session_id(TWIN_SID)
    out = storage.workspace_root() / "my_run" / "results" / "forensics" / "kw-twins"
    G.set_demo_session_id(None)
    shutil.copytree(REPO / "samples" / "demo_forensics" / "images", out / "images")
    suites = json.loads((REPO / "samples/demo_forensics/suites.json").read_text("utf-8"))
    suite: dict[str, Any] = suites["suites"][0]
    for twin in suite["twins"].values():
        if twin.get("image"):
            twin["image"] = str(out / "images" / Path(twin["image"]).name)
    suite["image"] = str(out / "images" / Path(suite["image"]).name)
    suite.update(sample=False, source="model-arena", replies={model: "ANSWER: 1"})
    suite.pop("sample_title", None)
    payload = {"suites": [suite], "missing_bundles": []}
    (out / "suites.json").write_text(json.dumps(payload), "utf-8")
    return out, suite


def _forensics_on(out: Path) -> Any:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(REPO / "apps" / "inspector.py"), default_timeout=120)
    app.session_state["_knotwork_demo_sid"] = TWIN_SID
    app.session_state["_knotwork_demo_pruned"] = True
    for k, v in (("cf_out", str(out)), ("cf_last", str(out)), ("cf_last_label", "a failure"),
                 ("fx_section", "Counterfactual twins")):  # fmt: skip
        app.session_state[k] = v
    app.run()
    app.switch_page("app_pages/forensics.py").run()
    assert not app.exception, app.exception
    return app


def test_live_twin_test_button_shows_a_verdict_in_the_demo(
    live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forensics, live demo tier: an Arena failure's twins get a Test button; pressing it asks the
    same model the twin questions (admitted like a run) and the diagnosis card shows the verdict."""
    from knotwork.arena import twin_test

    out, suite = _arena_suite("openai/gpt-5.4")
    text_answer = suite["twins"]["text_ir_twin"]["answer"]["canonical"]

    def fake_post(request: httpx.Request) -> httpx.Response:
        text_only = isinstance(json.loads(request.content)["messages"][-1]["content"], str)
        reply = f"ANSWER: {text_answer}" if text_only else "ANSWER: 1"
        body = {"choices": [{"message": {"content": reply}}], "usage": {"cost": 0.001}}
        return httpx.Response(200, json=body)

    real_run = twin_test.run
    admitted: list[float] = []
    monkeypatch.setattr(twin_test, "run", lambda s, m, k, o, transport=None: real_run(
        s, m, k, o, transport=httpx.MockTransport(fake_post)))  # fmt: skip
    monkeypatch.setattr(B, "admit", lambda sid, key, cap, d, **kw: admitted.append(cap) or None)
    app = _forensics_on(out)
    button = app.button(key=f"twin_test_{suite['bundle_id']}")
    assert not button.disabled
    button.click().run()
    assert not app.exception, app.exception
    assert admitted == [twin_test.RUN_CAP_USD]  # counted like a run in the demo
    captions = " ".join(str(c.value) for c in app.caption)
    assert "Tested on 4 twin(s)" in captions

    def walk(node: Any) -> list[Any]:
        kids = list(getattr(node, "children", {}).values())
        return kids + [x for k in kids for x in walk(k)]

    badges = " ".join(str(getattr(e, "proto", "")) for e in walk(app.main))
    assert "Vision failure" in badges and "Model solved it" in badges


def test_live_twin_test_is_off_for_a_model_outside_the_demo_list(live: Path) -> None:
    out, suite = _arena_suite("openai/gpt-4o")
    app = _forensics_on(out)
    assert app.button(key=f"twin_test_{suite['bundle_id']}").disabled
    assert any("not one of the live demo models" in str(c.value) for c in app.caption)


def test_live_twin_test_says_why_it_is_off_when_no_twin_exists(live: Path) -> None:
    out, suite = _arena_suite("openai/gpt-5.4")
    why = "this item was generated without a stored scene"
    suite["twins"] = {k: {"status": "unavailable", "reason": why} for k in suite["twins"]}
    payload = {"suites": [suite], "missing_bundles": []}
    (out / "suites.json").write_text(json.dumps(payload), "utf-8")
    app = _forensics_on(out)
    assert app.button(key=f"twin_test_{suite['bundle_id']}").disabled
    assert any(f"No twin could be built for this item: {why}" in str(c.value) for c in app.caption)
