"""The landing page and the colour-ablation view: the app opens on a one-page intro (the problem,
who it is for, the headline result), and Model Arena shows the v1 colour ablation recomputed from
the committed per-trial records, with every number read from files, never typed in."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from knotwork.arena import colour_ablation, storage
from knotwork.studio import calibration
from knotwork.studio import working_set as W

REPO = Path(__file__).resolve().parents[2]


# -- the loader ---------------------------------------------------------------------------------


def test_mcnemar_exact_matches_hand_values() -> None:
    assert colour_ablation.mcnemar_exact(0, 0) == 1.0
    assert colour_ablation.mcnemar_exact(4, 1) == pytest.approx(0.375)
    assert colour_ablation.mcnemar_exact(19, 1) == pytest.approx(
        2 * 21 / 2**20
    )  # (1 + 20) / 2^20, doubled
    assert colour_ablation.mcnemar_exact(1, 19) == colour_ablation.mcnemar_exact(19, 1)


def test_load_recomputes_the_committed_run() -> None:
    ab = colour_ablation.load()
    assert ab is not None and ab.pairs == 32
    by_name = {m.slug: m for m in ab.models}
    gpt = by_name["openai/gpt-5.4"]
    assert (gpt.unique_correct, gpt.mono_correct) == (19, 1)
    assert (gpt.only_unique, gpt.only_mono) == (19, 1)
    assert colour_ablation.format_p(gpt.p_value) == "4.0e-05"
    assert ab.lead() is gpt
    summary = json.loads((colour_ablation.RUN / "bench_live_summary.json").read_text())
    for slot, model in zip(colour_ablation.SLOTS, ab.models, strict=True):
        rec = summary["models"][slot]["color_ablation"]
        assert model.acc_unique == pytest.approx(rec["acc_unique"], abs=1e-4)
        assert model.acc_mono == pytest.approx(rec["acc_mono"], abs=1e-4)
    assert ab.chance_mono == pytest.approx(
        summary["models"]["vlm_a"]["color_ablation"]["chance_mono"]
    )
    assert ab.pair_images() is not None and colour_ablation.FIGURE.is_file()


def test_load_refuses_missing_or_inconsistent_files(tmp_path: Path) -> None:
    assert colour_ablation.load(tmp_path) is None
    for name in ("bench_live_summary.json", "trials.jsonl"):
        shutil.copy(colour_ablation.RUN / name, tmp_path / name)
    assert colour_ablation.load(tmp_path) is not None
    summary = json.loads((tmp_path / "bench_live_summary.json").read_text())
    summary["models"]["vlm_a"]["color_ablation"]["acc_mono"] = 0.5  # disagrees with the trials
    (tmp_path / "bench_live_summary.json").write_text(json.dumps(summary))
    assert colour_ablation.load(tmp_path) is None


# -- the pages ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("welcome")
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


def _text(app: AppTest) -> str:
    parts = [m.value for m in app.markdown] + [c.value for c in app.caption]
    return "\n".join(str(p) for p in parts)


def test_app_opens_on_the_welcome_page(app: AppTest) -> None:
    assert not app.exception, app.exception
    text = _text(app)
    assert "The problem." in text and "Who it's for." in text
    assert "GPT-5.4 traced 59% of cables correctly" in text and "3%" in text
    assert "p = 4.0e-05" in text
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Right once vs right every time"] == "83% vs 17%"
    assert metrics["Best model accuracy"] == "44.6%"
    assert metrics["Faults caught by the kernel"] == "16 / 16 classes"
    assert {"welcome_start", "welcome_evidence"} <= {b.key for b in app.button}
    # no hero stage is active on the landing page, and the guide strip stays off
    assert all(b.proto.type != "primary" for b in app.button if b.key.startswith("hero_nav_"))


def test_start_button_opens_the_studio(app: AppTest) -> None:
    app.button(key="welcome_start").click().run()
    assert not app.exception, app.exception
    assert app.session_state["item"]["certificate"]["verdict"] == "CERTIFIED"
    app.button(key="sys_welcome").click().run()  # System & Guide -> What is Knotwork?
    assert not app.exception, app.exception
    assert "Who it's for." in _text(app)


def test_evidence_button_opens_the_ablation_in_arena(app: AppTest) -> None:
    app.button(key="welcome_evidence").click().run()
    assert not app.exception, app.exception
    assert app.session_state["arena_home_view"] == "Colour Ablation · v1"
    metrics = {m.label: (m.value, m.delta) for m in app.metric}
    assert metrics["GPT-5.4"][0] == "59.4% → 3.1%"
    assert "p = 4.0e-05" in metrics["GPT-5.4"][1]
    assert len(metrics) == 3
    text = _text(app)
    assert "below the 17% a random guess gets" in text
    assert "not one of the audit's 32 scenes" in text
    table = app.dataframe[0].value
    assert list(table["Matched pairs"]) == [32, 32, 32]
    assert app.session_state["_knotwork_pages"]  # navigation registry is intact
