"""Meter board and PCB in the pipeline: OOD holdouts, difficulty read-outs, the PCB twin transforms,
and counterfactual twins for Studio-made Working Set items (no freshness receipt), which re-sample
from the seed and dials their `index.jsonl` row records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from knotwork.knotcore.contracts import Family
from knotwork.knotcore.seeds import SeedTree, json_digest
from knotwork.pipeline import counterfactual as cf
from knotwork.pipeline import ood
from knotwork.pipeline.generate import load_profile
from knotwork.plugins.payloads import validate_payload
from knotwork.plugins.pcb.plugin import BOARDS, FINISHES
from knotwork.plugins.registry import available, get_plugin
from knotwork.plugins.tangle.render import hex_rgb
from knotwork.studio import working_set as W
from knotwork.studio.present import difficulty_scores

PROFILE: dict[str, Any] = load_profile(cf.DEFAULT_PROFILE)


def _scene(plugin: str, family: str, seed: int, profile: dict[str, Any] = PROFILE) -> Any:
    return get_plugin(plugin).sample_scene(
        SeedTree(seed).child("test", plugin), dict(profile, _family=family)
    )


# ------------------------------------------------------------------ OOD holdouts
def test_every_plugin_declares_its_holdout_parameters() -> None:
    for plugin in available():
        assert ood.RANGE_PARAMS.get(plugin) or ood.CHOICE_PARAMS.get(plugin), plugin


@pytest.mark.parametrize(
    ("plugin", "held", "key", "value"),
    [("meterboard", "meters=4", "meters", [4, 4]),
     ("meterboard", "instrument_mix=bar", "instrument_mix", ["bar"]),
     ("pcb", "strands=11:12", "strands", [11, 12])],
)  # fmt: skip
def test_new_plugin_holdouts_resolve_and_sample(
    plugin: str, held: str, key: str, value: list[Any]
) -> None:
    hold = ood.resolve(plugin, "ood", PROFILE, None, None, [held])
    assert hold.record["params"] == {key: value}
    section = hold.profile[plugin]
    assert list(section[key]) == value
    for seed in range(3):
        for family in section["families"]:
            scene = _scene(plugin, family, seed, hold.profile)
            validate_payload(plugin, scene.payload)
            if plugin == "pcb":
                assert 11 <= scene.payload["n"] <= 12
            elif key == "meters":
                assert scene.payload["k"] == 4


def test_single_kind_meter_board_holdout_does_not_force_a_mix() -> None:
    hold = ood.resolve("meterboard", "ood", PROFILE, None, None, ["instrument_mix=bar"])
    for seed in range(4):
        scene = _scene("meterboard", "P1_READ_TRACE", seed, hold.profile)
        assert scene.payload["k"] >= 2


def test_unknown_holdout_parameter_is_still_refused() -> None:
    with pytest.raises(ValueError):
        ood.resolve("pcb", "ood", PROFILE, None, None, ["meters=4"])


# ------------------------------------------------------------------ difficulty read-outs
def test_difficulty_scores_read_meter_boards_and_pcbs_from_the_scene() -> None:
    pcb = _scene("pcb", "T1_TRACE", 5)
    got = difficulty_scores("pcb", {}, pcb.payload)
    assert got["reasoning"][1] == f"estimated from {pcb.payload['n']} traces"
    assert 0 <= got["reasoning"][0] <= 100 and 0 <= got["visual"][0] <= 100
    board = _scene("meterboard", "P1_READ_TRACE", 5)
    reasoning, how = difficulty_scores("meterboard", {}, board.payload)["reasoning"]
    assert 0 <= reasoning <= 100 and how.startswith(
        f"estimated from {board.payload['k']} meters of"
    )
    assert " 1 kinds" not in how and " 1 units" not in how
    small = copy.deepcopy(pcb.payload) | {"n": 5}
    big = copy.deepcopy(pcb.payload) | {"n": 12}
    assert difficulty_scores("pcb", {}, small)["reasoning"][0] == 0
    assert difficulty_scores("pcb", {}, big)["reasoning"][0] == 100


# ------------------------------------------------------------------ PCB twin transforms
def test_pcb_palette_swap_changes_finish_and_board_but_not_the_answer() -> None:
    plugin = get_plugin("pcb")
    at = SeedTree(11).child("pcb", "cf")
    scene = plugin.sample_scene(at, dict(PROFILE, _family="T1_TRACE"))
    question = plugin.questions(scene, at.child("q"), Family.T1_TRACE)
    finishes = [list(hex_rgb(h)) for h in FINISHES.values()]
    pay = copy.deepcopy(scene.payload)
    cf.palette_swap("pcb", pay)
    validate_payload("pcb", pay)
    assert all(c in finishes for c in pay["colors"]) and pay["colors"] != scene.payload["colors"]
    assert pay["render"]["background_rgb"] in [list(b) for b in BOARDS]
    assert pay["render"]["background_rgb"] != scene.payload["render"]["background_rgb"]
    twin = scene.model_copy(update={"payload": pay})
    assert plugin.symbolic_answer(twin, question) == plugin.symbolic_answer(scene, question)
    clean = copy.deepcopy(scene.payload)
    cf.perceptual_clean("pcb", clean)
    assert clean["render"]["background_rgb"] == scene.payload["render"]["background_rgb"]


# ------------------------------------------------------------------ Working Set twins
def test_studio_scene_rebuilds_every_starter_item_exactly() -> None:
    for row in W.WorkingSet(W.STARTER).rows():
        bundle = W.STARTER / row["dir"]
        task = json.loads((bundle / "task.json").read_text(encoding="utf-8"))
        assert (
            str(task["seed_path"]).startswith("s:studio/")
            and cf.dataset_of(bundle, W.STARTER) is None
        )
        scene = cf.studio_scene(bundle, W.STARTER, task, PROFILE)
        assert json_digest(scene.model_dump(mode="json")) == task["scene_id"], row["plugin"]


def test_studio_scene_refuses_a_row_without_its_dials(tmp_path: Path) -> None:
    shutil.copytree(W.STARTER, tmp_path / "ws")
    index = tmp_path / "ws" / "index.jsonl"
    rows = [json.loads(x) for x in index.read_text(encoding="utf-8").splitlines() if x]
    target = next(r for r in rows if r.get("difficulty"))
    target["difficulty"] = {k: 0 for k in target["difficulty"] if isinstance(target["difficulty"][k], (int, float))} or None  # fmt: skip
    index.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    bundle = tmp_path / "ws" / target["dir"]
    task = json.loads((bundle / "task.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        cf.studio_scene(bundle, tmp_path / "ws", task, PROFILE)


@pytest.mark.slow
def test_every_starter_domain_gets_certified_twins(tmp_path: Path) -> None:
    """The Forensics page's 'Generate counterfactual twins' on the Working Set: every domain, the
    newest two included, gets certified visual twins and a scene-based text twin."""
    data = tmp_path / "ws"
    shutil.copytree(W.STARTER, data)
    rows = W.WorkingSet(data).rows()
    failures = tmp_path / "failures.jsonl"
    failures.write_text("".join(json.dumps({"bundle_id": r["bundle_id"]}) + "\n" for r in rows))
    assert cf.run_counterfactual(data, failures, tmp_path / "out") == 0
    suites = json.loads((tmp_path / "out" / "suites.json").read_text(encoding="utf-8"))["suites"]
    by_plugin = {s["plugin"]: s["twins"] for s in suites}
    assert set(by_plugin) == {r["plugin"] for r in rows}
    for plugin, twins in by_plugin.items():
        certified = [k for k in cf.VISUAL if twins[k].get("status") == "certified"]
        assert len(certified) >= 2, (plugin, {k: twins[k].get("reason") or twins[k].get("codes") for k in cf.VISUAL})  # fmt: skip
        assert twins["text_ir_twin"]["source"] == "scene", plugin
    pcb = by_plugin["pcb"]
    assert pcb["palette_swap"]["status"] == pcb["perceptual_clean"]["status"] == "certified"
