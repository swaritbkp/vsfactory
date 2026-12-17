"""Seen on a live call: Arena -> Send failure to Forensics showed the failure once, but reopening
Forensics later showed the committed example puzzle instead. Forensics must keep the visitor's
own last Arena failure and say whose puzzle is on screen."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from knotwork.arena import storage
from knotwork.studio import working_set as W

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def env(tmp_path: Path) -> Iterator[Path]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(W.ENV, str(tmp_path / "working_set"))
        mp.setenv(storage.ROOT_ENV, str(tmp_path / "arena"))
        mp.setenv("KNOTWORK_NETWORK", "deny")
        mp.delenv("OPENROUTER_API_KEY", raising=False)
        yield tmp_path


def _banners(app: AppTest) -> str:
    return " ".join(str(e.value) for e in [*app.success, *app.info])


def test_forensics_keeps_the_arena_failure_after_leaving_and_coming_back(env: Path) -> None:
    mine = env / "arena" / "my_run" / "forensics" / "kw-mine"
    shutil.copytree(REPO / "samples" / "demo_forensics", mine)  # stands in for build_suite output
    app = AppTest.from_file(str(REPO / "apps" / "inspector.py"), default_timeout=120).run()
    label = "openai/gpt-5.4 answered 3 on PCB · T1_TRACE (certified 6)"
    for key, value in (("cf_out", str(mine)), ("cf_last", str(mine)), ("cf_last_label", label),
                       ("fx_section", "Counterfactual twins")):  # fmt: skip
        app.session_state[key] = value  # exactly what Arena's Send failure to Forensics sets
    app.switch_page("app_pages/forensics.py").run()
    assert not app.exception, app.exception
    assert f"Your Arena failure: {label}" in _banners(app)
    app.switch_page("app_pages/studio.py").run()
    # in the browser Streamlit drops a widget's key once its page is left; AppTest keeps it, so
    # drop it here exactly as the browser does before Forensics is reopened
    del app.session_state["cf_out"]
    app.switch_page("app_pages/forensics.py").run()
    assert not app.exception, app.exception
    assert app.session_state["cf_out"] == str(mine)
    assert f"Your Arena failure: {label}" in _banners(app)
    assert "saved example" not in _banners(app)


def test_forensics_says_when_it_shows_the_saved_example(env: Path) -> None:
    app = AppTest.from_file(str(REPO / "apps" / "inspector.py"), default_timeout=120).run()
    app.switch_page("app_pages/forensics.py").run()
    assert not app.exception, app.exception
    assert "This is a saved example, not your run" in _banners(app)
