"""Meter board: mixed dials, 7-segment LCDs and LED bars with printed units (SPEC D-52)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from plugin_helpers import jobs_for, run_all

from knotwork.knotcore.contracts import FAULT_EXPECTED, FaultCode
from knotwork.knotcore.display import CORES, DIGITS
from knotwork.knotcore.seeds import SeedTree
from knotwork.plugins.meterboard import PLUGIN
from knotwork.plugins.meterboard.displays import PATTERN, SEGMENTS, seg7_text
from knotwork.plugins.meterboard.plugin import kw, leader_ok, strand_gauge
from knotwork.plugins.payloads import validate_payload

FAMS = [f.value for f in PLUGIN.families]


def test_digit_patterns_agree_with_the_kernel() -> None:
    assert {v: k for k, v in DIGITS.items()} == {k: v for k, v in PATTERN.items()}


def test_segment_shapes_cover_kernel_cores_only() -> None:
    """Each kernel core lies inside its own segment's box and outside every other segment's box,
    so a correctly drawn digit is never read ambiguously."""
    for s, (fx0, fx1, fy0, fy1) in SEGMENTS.items():
        cx, cy, hx, hy = CORES[s]
        assert fx0 < cx - hx and cx + hx < fx1 and fy0 < cy - hy and cy + hy < fy1, s
        for o, (ox0, ox1, oy0, oy1) in SEGMENTS.items():
            if o != s:
                apart = cx + hx < ox0 or cx - hx > ox1 or cy + hy < oy0 or cy - hy > oy1
                assert apart, (s, o)


@pytest.mark.parametrize(
    ("value", "places", "lit"),
    [
        (9.6, 1, ["", "", PATTERN["9"] + "p", PATTERN["6"]]),
        (0.048, 3, [PATTERN["0"] + "p", PATTERN["0"], PATTERN["4"], PATTERN["8"]]),
        (4700.0, 0, [PATTERN["4"], PATTERN["7"], PATTERN["0"], PATTERN["0"]]),
    ],
)
def test_seg7_text(value: float, places: int, lit: list[str]) -> None:
    assert seg7_text(value, places, 4) == lit


def test_seg7_text_refuses_overflow() -> None:
    with pytest.raises(ValueError):
        seg7_text(12345.0, 0, 4)


def test_scenes_are_valid_and_mixed(profile: dict[str, Any]) -> None:
    for i, fam in enumerate(FAMS * 2):
        scene = PLUGIN.sample_scene(SeedTree(31).child("mb", i), dict(profile, _family=fam))
        pay = scene.payload
        validate_payload("meterboard", pay)
        kinds = {x["kind"] for x in pay["instruments"]}
        assert len(kinds) >= 2, kinds  # mixed_board: at least two instrument kinds
        if fam == "P3_ARGMAX_PORT":
            assert leader_ok(pay, float(pay["grade_tol"]), 3.0)
            assert max(kw(pay["instruments"][g]) for g in strand_gauge(pay).values()) > 0
        if fam == "P6_BYPASS":
            assert pay["bypass"] is not None
            assert pay["bypass"]["label"] not in pay["sockets"].values()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[dict[str, Any]]]:
    work = tmp_path_factory.mktemp("meterboard")
    jobs = jobs_for("meterboard", FAMS, 6, work, tag="clean")
    for f in ("M15", "M16"):
        jobs += jobs_for("meterboard", FAMS, 3, work, root=77, fault=f, tag=f)
    return run_all(jobs)


def test_every_family_certifies(runs: dict[str, list[dict[str, Any]]]) -> None:
    res = runs["clean"]
    bad = [(r["family"], r["codes"]) for r in res if r["verdict"] != "CERTIFIED"]
    assert not bad
    assert {r["family"] for r in res} == set(FAMS)


@pytest.mark.parametrize("fault", ["M15", "M16"])
def test_meter_faults_are_caught(runs: dict[str, list[dict[str, Any]]], fault: str) -> None:
    hit = [r for r in runs[fault] if r["effective"]]
    assert hit
    want = FAULT_EXPECTED[FaultCode(fault)].value
    assert all(r["verdict"] != "CERTIFIED" and want in r["codes"] for r in hit), hit


def test_twins_answer_differently_or_same(profile: dict[str, Any]) -> None:
    for i, fam in enumerate(PLUGIN.families):
        at = SeedTree(41).child("tw", i)
        scene = PLUGIN.sample_scene(at.child("scene"), dict(profile, _family=fam.value))
        q = PLUGIN.questions(scene, at.child("question"), fam)
        twin, _ = PLUGIN.causal_twin(scene, q, at.child("causal"))
        assert (
            PLUGIN.symbolic_answer(twin, q).canonical != PLUGIN.symbolic_answer(scene, q).canonical
        )
        same = PLUGIN.nuisance_twin(scene, q, at.child("nuisance"))
        assert (
            PLUGIN.symbolic_answer(same, q).canonical == PLUGIN.symbolic_answer(scene, q).canonical
        )


def test_bundle_paths_are_files(runs: dict[str, list[dict[str, Any]]]) -> None:
    assert all(Path(r["dir"], "beauty.png").is_file() for r in runs["clean"])
