"""Every plugin is a Model Arena domain: labels, time estimates, block specs, the regression gate's
case schema and the headless campaign runner all take `meterboard` and `pcb` like the first four,
and the committed Claude model test reads back with the numbers its report states."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from knotwork.arena import campaign_yaml, claude_tests, planning
from knotwork.arena.regression import RegressionCase
from knotwork.arena.schemas import DOMAIN_LABELS, BlockSpec, Domain, SessionConfig, domain_label
from knotwork.plugins.registry import available

NEW = ("meterboard", "pcb")


def test_every_plugin_is_an_arena_domain_with_a_label_and_a_time() -> None:
    plugins = set(available())
    assert set(get_args(Domain)) == plugins == set(DOMAIN_LABELS) == set(planning.SECONDS_PER_ITEM)
    assert all(planning.SECONDS_PER_ITEM[p] > 0 for p in plugins)
    assert domain_label("pcb") == "PCB" and domain_label("meterboard") == "Meter board"
    assert domain_label("rack_patch") == "Rack patch-bay"
    assert domain_label("some_new_thing") == "Some New Thing"  # unknown names stay readable


@pytest.mark.parametrize("domain", NEW)
def test_new_domains_are_valid_blocks_and_regression_cases(domain: str) -> None:
    block = BlockSpec(block_id="b1", domain=domain, preset="High stress", n=3, seed=1)  # type: ignore[arg-type]
    assert block.label.startswith(DOMAIN_LABELS[domain])
    case = RegressionCase(
        case_id="c1", domain=domain, seed=7, question_family="F1",  # type: ignore[arg-type]
        expected_answer={"answer": "A"},
    )  # fmt: skip
    assert case.domain == domain
    with pytest.raises(ValidationError):
        BlockSpec(block_id="b1", domain="not_a_plugin", preset="Clean", n=1, seed=1)  # type: ignore[arg-type]


def test_preflight_times_new_domain_blocks_from_their_own_rate() -> None:
    blocks = [BlockSpec(block_id=f"b{i}", domain=d, preset="Clean", n=10, seed=i)  # type: ignore[arg-type]
              for i, d in enumerate(NEW)]  # fmt: skip
    cfg = SessionConfig(
        session_name="six", slug="six", data_dir="d", results_dir="r",
        default_models=["m/a"], blocks=blocks,
    )  # fmt: skip
    pre = planning.preflight(cfg, None, gen_workers=1)
    expected = 10 * (planning.SECONDS_PER_ITEM["meterboard"] + planning.SECONDS_PER_ITEM["pcb"])
    assert pre.gen_seconds == pytest.approx(expected)


def test_mock_campaign_runs_meterboard_and_pcb_blocks_end_to_end(arena_root: Path) -> None:
    """The headless `knot arena-run` path: generate, certify, ask the offline mock, grade."""
    cfg = campaign_yaml.load_campaign_yaml(
        "session_name: Six domain check\nmode: mock\ndata_mode: generate\n"
        "default_models: [mock/model-a]\nblocks:\n"
        "  - {block_id: b1, domain: meterboard, preset: Clean, n: 2, seed: 100}\n"
        "  - {block_id: b2, domain: pcb, preset: High stress, n: 2, seed: 200}\n"
    )
    code, text = campaign_yaml.run_campaign(
        cfg, arena_root / "results", arena_root / "data", make_report=True
    )
    assert code == 0, text
    assert "Meter board" in text and "PCB" in text and "trials=4/4" in text


def test_claude_test_panel_reads_the_committed_run() -> None:
    ct = claude_tests.load()
    assert ct is not None and ct.n_items == 96
    board = {r["Model"]: r for r in ct.headline()}
    assert list(board) == ["Claude Opus 5.5", "Claude Sonnet 5.5", "Claude Haiku 5.5"]
    assert board["Claude Opus 5.5"]["Correct"] == "76 / 96"
    assert board["Claude Sonnet 5.5"]["Correct"] == "52 / 96"
    assert board["Claude Haiku 5.5"]["Correct"] == "42 / 96"
    assert round(ct.chance, 3) == 0.244
    domains = [r["Domain"] for r in ct.by_plugin()]
    assert sorted(domains) == sorted(DOMAIN_LABELS.values())
    assert all(r["Items"] == 16 for r in ct.by_plugin())
    assert ct.report.is_file()


def test_claude_test_panel_is_absent_without_its_summary(tmp_path: Path) -> None:
    assert claude_tests.load(tmp_path) is None
    (tmp_path / "summary.json").write_text("{not json", encoding="utf-8")
    assert claude_tests.load(tmp_path) is None
