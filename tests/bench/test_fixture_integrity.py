"""The committed bench fixtures are the bundles the generator wrote: every content edit is caught.

`test_bench_cli.py` proves the bench replays reproducibly, but a replay and a fresh mock recording
read the same fixture files, so an edit to `claims.json` moves both sides together and passes. This
module re-derives each fixture bundle's content-addressed `bundle_id` (SPEC 3) from its files, the
digest step of `knot verify`, which needs no plugin code. The fixtures ship without `id_buffer.png`
and `masks/` (`scripts/build_bench_fixtures.py`), so those entries keep the digests recorded at
generation; `beauty.png`, `manifest.json`, `claims.json` and the question and answer in `task.json`
are recomputed from disk. The colour-ablation renders in `_derived` are re-coloured copies of a base
bundle (same scene, same claims), so each must keep its base bundle's claims exactly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from knotwork.knotcore import seeds
from knotwork.knotcore.contracts import TaskBundle
from knotwork.pipeline.io import bundle_id_for, read_json, read_jsonl

FIX = Path(__file__).resolve().parent / "fixtures" / "data"
ON_DISK = ("beauty.png", "manifest.json", "claims.json")
BUNDLES = sorted(p for p in FIX.glob("*/bundles/kw-*") if p.is_dir())
ABLATIONS = sorted(p for p in (FIX / "_derived" / "ablation").glob("kw-*") if p.is_dir())


def _on_disk_digests(d: Path) -> dict[str, str]:
    import numpy as np
    from PIL import Image

    with Image.open(d / "beauty.png") as im:
        beauty = seeds.array_digest(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return {
        "beauty.png": beauty,
        "manifest.json": seeds.json_digest(read_json(d / "manifest.json")),
        "claims.json": seeds.json_digest(read_json(d / "claims.json")),
    }


def test_fixture_bundles_present() -> None:
    assert len(BUNDLES) == 12
    assert len(ABLATIONS) == 6
    listed = {r["dir"] for ds in ("tangle", "panel") for r in read_jsonl(FIX / ds / "index.jsonl")}
    assert listed == {str(p.relative_to(p.parents[1])) for p in BUNDLES}


@pytest.mark.parametrize("d", BUNDLES, ids=lambda p: f"{p.parents[1].name}/{p.name}")
def test_fixture_bundle_id_recomputes_from_files(d: Path) -> None:
    task = TaskBundle.model_validate(read_json(d / "task.json"))
    disk = _on_disk_digests(d)
    changed = sorted(k for k in ON_DISK if disk[k] != task.files.get(k))
    files = {**task.files, **disk}
    bid = bundle_id_for(files, task.question, task.answer)
    assert not changed, f"{d.name}: files changed since generation: {', '.join(changed)}"
    assert bid == task.bundle_id == d.name, (
        f"{d.name}: bundle_id recomputed {bid} != recorded {task.bundle_id} (question or answer edited)"
    )


@pytest.mark.parametrize("d", ABLATIONS, ids=lambda p: p.name)
def test_ablation_render_keeps_base_claims(d: Path) -> None:
    base = FIX / "tangle" / "bundles" / d.name
    assert (base / "task.json").is_file(), f"ablation {d.name} has no base bundle"
    assert read_json(d / "claims.json") == read_json(base / "claims.json"), (
        f"ablation {d.name}: claims.json differs from its base bundle"
    )
