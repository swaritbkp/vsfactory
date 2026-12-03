"""PCB board: the tangle drawn as copper traces on a circuit board (SPEC D-52)."""

from __future__ import annotations

from typing import Any

import pytest
from plugin_helpers import jobs_for, run_all

from knotwork.knotcore.seeds import SeedTree
from knotwork.plugins.payloads import validate_payload
from knotwork.plugins.pcb import PLUGIN
from knotwork.plugins.pcb.plugin import BOARDS, FINISHES

FAMS = [f.value for f in PLUGIN.families]


def test_scenes_are_boards(profile: dict[str, Any]) -> None:
    for i, fam in enumerate(FAMS):
        scene = PLUGIN.sample_scene(SeedTree(5).child("pcb", i), dict(profile, _family=fam))
        pay = scene.payload
        validate_payload("pcb", pay)
        assert pay["layout"]["kind"] == "strip" and pay["style"] == "flat"
        assert tuple(pay["render"]["background_rgb"]) in BOARDS
        assert pay["finish"] in (*FINISHES, "mixed")


def test_nuisance_twin_stays_a_board(profile: dict[str, Any]) -> None:
    at = SeedTree(6)
    scene = PLUGIN.sample_scene(at.child("scene"), dict(profile, _family="T1_TRACE"))
    q = PLUGIN.questions(scene, at.child("q"), PLUGIN.families[0])
    twin = PLUGIN.nuisance_twin(scene, q, at.child("nuisance"))
    pay = twin.payload
    assert pay["style"] == "flat"
    assert tuple(pay["render"]["background_rgb"]) in BOARDS
    assert pay["render"]["background_rgb"] != scene.payload["render"]["background_rgb"]
    assert PLUGIN.symbolic_answer(twin, q).canonical == PLUGIN.symbolic_answer(scene, q).canonical


def test_prompts_speak_of_boards(profile: dict[str, Any]) -> None:
    for i, fam in enumerate(PLUGIN.families):
        at = SeedTree(8).child("p", i)
        scene = PLUGIN.sample_scene(at.child("scene"), dict(profile, _family=fam.value))
        q = PLUGIN.questions(scene, at.child("q"), fam)
        assert "circuit board" in q.text and q.program_id.startswith("pcb/")


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[dict[str, Any]]]:
    return run_all(jobs_for("pcb", FAMS, 6, tmp_path_factory.mktemp("pcb"), tag="clean"))


def test_every_family_certifies(runs: dict[str, list[dict[str, Any]]]) -> None:
    res = runs["clean"]
    assert not [(r["family"], r["codes"]) for r in res if r["verdict"] != "CERTIFIED"]
    assert {r["family"] for r in res} == set(FAMS)
