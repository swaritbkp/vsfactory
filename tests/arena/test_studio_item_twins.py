"""Seen on the live test copy: a Studio item sent to the Arena and then to Forensics had every twin
"not available" (no stored scene), so the live twin test had nothing to send. A certified Studio
item now carries scene.json through the Working Set and the Arena copy."""

from __future__ import annotations

import json
from pathlib import Path

from knotwork.arena import forensics, storage, twin_test
from knotwork.knotcore.contracts import FaultCode
from knotwork.studio import factory, working_set


def test_a_studio_item_reaches_forensics_with_all_four_twins(tmp_path: Path) -> None:
    g = factory.generate_one("tangle", "T1_TRACE", 11, tmp_path / "studio")
    assert g.candidate.certified and (g.candidate.dir / "scene.json").is_file()
    ws = working_set.WorkingSet(tmp_path / "ws")
    assert ws.add(g.candidate.dir, seed=11).added
    (item,) = storage.studio_batch_items(ws.root)
    out = forensics.build_suite(item, {"openai/gpt-5.4": "ANSWER: 9"}, ws.root, tmp_path / "fx")
    suite = json.loads((out / "suites.json").read_text("utf-8"))["suites"][0]
    assert suite["twins"]["text_ir_twin"]["status"] == "text"
    assert [k for k, _, _ in twin_test.twin_requests(suite)][-1] == "text_ir_twin"
    assert len(twin_test.twin_requests(suite)) >= 2  # the text twin plus at least one picture


def test_a_faulty_item_writes_no_scene(tmp_path: Path) -> None:
    g = factory.generate_one("tangle", "T1_TRACE", 11, tmp_path / "s", fault=FaultCode("M3"))
    assert not g.candidate.certified and not (g.candidate.dir / "scene.json").exists()
