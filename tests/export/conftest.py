"""The shared dev dataset (every family, with twins) and its full export for the export tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

PROFILE = Path(__file__).resolve().parents[2] / "configs" / "default_profile.yaml"


@pytest.fixture(scope="session")
def export_data(datasets: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("export_data")
    for plugin in ("tangle", "gauge", "panel"):
        shutil.copytree(datasets / f"data_{plugin}", root / plugin)
    from knotwork.pipeline.generate import run_generate

    # P6_BYPASS exists only on the meter board
    rc = run_generate("meterboard", 1, root / "meterboard", 5, "offline", PROFILE, "dev", True,
                      None, 0, plan=["P6_BYPASS"])  # fmt: skip
    assert rc == 0
    return root


@pytest.fixture(scope="session")
def exported(export_data: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    from knotwork.export.run import run_export

    out = tmp_path_factory.mktemp("export_out")
    assert run_export(export_data, "all", out, None) == 0
    return out
