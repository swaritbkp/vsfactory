"""The pages show all six plugins on the live Streamlit API: Studio offers and certifies Meter board
and PCB items, Forensics names the new faults by domain, and Model Arena opens the committed
Claude model test of Dec 1 beside the Nov 27 audit."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from knotwork.arena import claude_tests, storage
from knotwork.studio import calibration
from knotwork.studio import working_set as W

REPO = Path(__file__).resolve().parents[2]
ARENA_VIEWS = ["Showcase · 531-Call Audit", "Claude Test · Dec 1", "Colour Ablation · v1",
               "New Session", "Reward Verifier Sandbox"]  # fmt: skip


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("six")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(W.ENV, str(root / "working_set"))
        mp.setenv(storage.ROOT_ENV, str(root / "arena"))
        mp.setenv("KNOTWORK_NETWORK", "deny")
        mp.delenv("OPENROUTER_API_KEY", raising=False)
        mp.setattr(calibration, "LOG", root / "human_calibration.jsonl")
        yield root


@pytest.fixture
def app(env: Path) -> AppTest:
    return AppTest.from_file(str(REPO / "apps" / "inspector.py"), default_timeout=240).run()


def test_arena_opens_the_claude_test_beside_the_audit(app: AppTest) -> None:
    app.switch_page("app_pages/arena.py").run()
    assert not app.exception, app.exception
    group = app.button_group(key="arena_home_view")
    assert [str(o.content) for o in group.proto.options] == ARENA_VIEWS
    group.set_value("Claude Test · Dec 1").run()
    assert not app.exception, app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert set(claude_tests.MODELS.values()) <= set(metrics)
    assert metrics["Claude Opus 5.5"].startswith("79")
    board = next(d.value for d in app.dataframe if "pass@2" in d.value.columns)
    assert list(board["Model"]) == list(claude_tests.MODELS.values())
    domains = next(d.value for d in app.dataframe if "Domain" in d.value.columns)
    assert {"Meter board", "PCB", "Rack patch-bay"} <= set(domains["Domain"]) and len(domains) == 6
    assert any(d.label == "Download the full report (.md)" for d in app.get("download_button"))


@pytest.mark.parametrize(("plugin", "label"), [("meterboard", "Meter board"), ("pcb", "PCB")])
def test_studio_offers_and_certifies_the_new_plugins(app: AppTest, plugin: str, label: str) -> None:
    app.switch_page("app_pages/studio.py").run()
    assert not app.exception, app.exception
    group = app.button_group(key="plugin")
    shown = {str(o.content) for o in group.proto.options}
    assert label in shown and {"Rack patch-bay", "Tangle", "Gauge", "Panel"} <= shown
    group.set_value(plugin).run()
    assert not app.exception, app.exception
    app.button(key="generate").click().run()
    assert not app.exception, app.exception
    item = app.session_state["item"]
    assert (
        item["task"]["plugin"] == plugin and item["task"]["certificate"]["verdict"] == "CERTIFIED"
    )
    assert "difficulty" in item  # the dials (or none) are kept, so the twins can re-sample it


def test_forensics_names_the_new_faults_by_domain(app: AppTest) -> None:
    app.switch_page("app_pages/forensics.py").run()
    assert not app.exception, app.exception
    app.button_group(key="fx_section").set_value("Fault proofs").run()
    assert not app.exception, app.exception
    options = app.selectbox(key="fp_fault").options
    assert any("Meter board" in o for o in options) and not any("Meterboard" in o for o in options)
