"""The verl launcher never validates on its training items: fresh OOD items rendered on the
curriculum's reserved seed range become a verl file of their own (`write_verl_split`), the
launcher reads validation from it, and it refuses to run without it or when train and validation
are the same file. Offline: no rendering (fixture bundles) and a stand-in `python3` for verl."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from knotwork.arena import storage
from knotwork.posttrain import curriculum
from posttrain_fixtures import session

KERNEL = "b" * 64
BASH = shutil.which("bash")


@pytest.fixture
def fixture_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list, dict]:
    monkeypatch.setenv(storage.ROOT_ENV, str(tmp_path))
    cfg = session(tmp_path)
    data = storage.resolve(cfg.data_dir)
    spec = curriculum.analyze(storage.resolve(cfg.results_dir))
    return data, storage.dataset_items(data), spec


def test_write_verl_split_rows_are_tagged_and_resolve_from_the_pack(
    fixture_items: tuple[Path, list, dict], tmp_path: Path
) -> None:
    data, items, spec = fixture_items
    pack = tmp_path / "pack"
    ood = pack / "ood_eval_data"
    shutil.copytree(data, ood)
    n = curriculum.write_verl_split(ood, items, spec, KERNEL, "ood")
    assert n == len(items) == 8
    rows = pq.read_table(ood / "grpo_rlvr_verl.parquet").to_pylist()
    lines = [json.loads(x) for x in (ood / "grpo_rlvr_verl.jsonl").read_text().splitlines()]
    assert len(rows) == len(lines) == n
    for row in rows:
        info = row["extra_info"]
        assert info["split"] == "ood" and info["kernel_sha256"] == KERNEL
        image = row["images"][0]["image"]
        assert image.startswith("ood_eval_data/images/") and (pack / image).is_file()
        assert row["reward_model"]["style"] == "rule" and info["vcot_boxes_1000"]
    seeds = {r["extra_info"]["seed"] for r in rows}
    assert seeds == {i.seed for i in items}


def test_pack_rows_still_say_eval_mined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(storage.ROOT_ENV, str(tmp_path))
    cfg = session(tmp_path)
    data = storage.resolve(cfg.data_dir)
    items = storage.dataset_items(data)
    spec = curriculum.analyze(storage.resolve(cfg.results_dir))
    out = tmp_path / "packrows"
    recs = curriculum.build_records(cfg, items, {}, spec, out, KERNEL)
    assert {r["extra_info"]["split"] for r in recs["grpo"]} == {"eval_mined"}


def test_generate_from_spec_writes_the_verl_split(
    fixture_items: tuple[Path, list, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, items, _ = fixture_items
    by_seed = {}
    for k, item in enumerate(items):
        by_seed[20_000 + k] = item
    spec = {"slug": "fixture", "seeds": {"disjoint": True},
            "blocks": [{"block_id": "b1", "domain": "rack_patch", "preset": "Clean",
                        "ood_seed_range": [20_000, 20_000 + len(items) - 1]}]}  # fmt: skip
    spec_path = tmp_path / "curriculum_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def fake_job(job: dict) -> dict:  # copies a certified fixture bundle instead of rendering
        src = by_seed[job["seed"]]
        rel = f"{job['block_id']}/{job['index']:05d}/a0"
        shutil.copytree(data / src.dir, Path(job["data_dir"]) / rel)
        return src.model_copy(update={"block_id": job["block_id"], "item_index": job["index"],
                                      "seed": job["seed"], "dir": rel}).model_dump()  # fmt: skip

    from knotwork.arena import generation, report

    monkeypatch.setattr(generation, "make_item_job", fake_job)
    monkeypatch.setattr(report, "provenance", lambda: {"kernel_sha256": KERNEL})
    out = tmp_path / "pack" / "ood_eval_data"
    assert curriculum.generate_from_spec(spec_path, out, "ood") == 0
    rows = pq.read_table(out / "grpo_rlvr_verl.parquet").to_pylist()
    assert len(rows) == len(items)
    assert {r["extra_info"]["split"] for r in rows} == {"ood"}
    assert min(r["extra_info"]["seed"] for r in rows) == 20_000


# ------------------------------------------------------------------ the launcher itself
def _pack(tmp_path: Path) -> tuple[Path, Path, Path]:
    pack = tmp_path / "posttrain_pack"
    kit = curriculum.export_kit(pack / "rlvr_kit")
    (pack / "grpo_rlvr_verl.parquet").write_bytes(b"pack")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "verl_args.txt"
    fake = fake_bin / "python3"
    fake.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{log}"\n', encoding="utf-8")
    fake.chmod(0o755)
    return pack, kit["run_verl_grpo.sh"], log


def _launch(script: Path, tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    full = {**os.environ, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", **env}
    for name in ("TRAIN_FILES", "VAL_FILES"):
        if name not in env:
            full.pop(name, None)
    return subprocess.run([BASH, str(script)], capture_output=True, text=True, env=full,
                          check=False, timeout=60)  # fmt: skip


def _args(log: Path) -> dict[str, str]:
    pairs = [a.split("=", 1) for a in log.read_text().splitlines() if "=" in a]
    return {k: v for k, v in pairs}


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_launcher_refuses_without_ood_validation(tmp_path: Path) -> None:
    pack, script, log = _pack(tmp_path)
    done = _launch(script, tmp_path)
    assert done.returncode == 2 and "No OOD validation file" in done.stderr
    assert not log.exists()  # verl never started


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_launcher_validates_on_ood_and_prefers_fresh_training_items(tmp_path: Path) -> None:
    pack, script, log = _pack(tmp_path)
    (pack / "ood_eval_data").mkdir()
    (pack / "ood_eval_data" / "grpo_rlvr_verl.parquet").write_bytes(b"ood")
    done = _launch(script, tmp_path)
    assert done.returncode == 0, done.stderr
    args = _args(log)
    assert args["data.val_files"] == str(pack / "ood_eval_data" / "grpo_rlvr_verl.parquet")
    assert args["data.train_files"] == str(pack / "grpo_rlvr_verl.parquet")
    (pack / "train_data").mkdir()
    (pack / "train_data" / "grpo_rlvr_verl.parquet").write_bytes(b"train")
    assert _launch(script, tmp_path).returncode == 0
    assert _args(log)["data.train_files"] == str(pack / "train_data" / "grpo_rlvr_verl.parquet")


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_launcher_refuses_the_same_file_for_train_and_validation(tmp_path: Path) -> None:
    pack, script, log = _pack(tmp_path)
    same = str(pack / "grpo_rlvr_verl.parquet")
    done = _launch(script, tmp_path, TRAIN_FILES=same, VAL_FILES=same)
    assert done.returncode == 2 and "the same" in done.stderr and not log.exists()


def test_trl_launcher_prefers_fresh_training_items() -> None:
    assert 'PACK / "train_data" / "grpo_rlvr_verl.jsonl"' in curriculum.TRL_PY
    assert "with train_file().open" in curriculum.TRL_PY
