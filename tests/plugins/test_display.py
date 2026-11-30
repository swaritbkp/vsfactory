"""Kernel display primitives: 7-segment and LED-bar READ, units, faults (SPEC D-52)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fixtures import CFG

from knotwork.knotcore.contracts import ClaimSet, ErrorCode
from knotwork.knotcore.display import read, unit_of
from knotwork.knotcore.io import KernelFault, load_bundle
from knotwork.pipeline.io import write_claims
from knotwork.plugins.meterboard import displays
from knotwork.plugins.tangle.render import LABEL_RGB
from knotwork.render.canvas import make_canvas, render_cfg

PROFILE = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "configs" / "default_profile.yaml").read_text("utf-8")
)
RENDER: dict[str, Any] = render_cfg(PROFILE)


def _lcd(tmp: Path, value: float, places: int, dim: tuple[int, str] | None = None,
         unit: str = "kW") -> Path:  # fmt: skip
    c = make_canvas(RENDER)
    e = displays.draw_seg7(c, "fx", "m1", (300.0, 300.0), 4, displays.seg7_text(value, places, 4),
                           "red", dim)  # fmt: skip
    u = c.new_object(
        "fx/label:unit_m1", "label", LABEL_RGB, parent="fx/labels:u", label_text=unit.upper()
    )
    c.text(u, (420.0, 440.0), unit, 26)
    c.finish(tmp, "fx", terminals=[], displays=[e.model_copy(update={"unit_obj": u})])
    write_claims(tmp, ClaimSet(plugin="fx", claims=[]))
    return tmp


def _bar(tmp: Path, lit: int, dim: int | None = None) -> Path:
    c = make_canvas(RENDER)
    e = displays.draw_bar(c, "fx", "m1", (300.0, 300.0), 10, lit, ("0", "50"), LABEL_RGB, dim)
    c.finish(tmp, "fx", terminals=[], displays=[e])
    write_claims(tmp, ClaimSet(plugin="fx", claims=[]))
    return tmp


@pytest.mark.parametrize(("value", "places"), [(9.6, 1), (0.048, 3), (4700.0, 0), (88.8, 1)])
def test_seg7_reads_the_lit_digits(tmp_path: Path, value: float, places: int) -> None:
    b = load_bundle(_lcd(tmp_path, value, places))
    (v, tol), ev = read(b, "fx/display:m1", CFG)
    assert v == pytest.approx(value) and tol == pytest.approx(0.5 * 10.0**-places), ev


def test_seg7_half_lit_segment_is_a_fault(tmp_path: Path) -> None:
    b = load_bundle(_lcd(tmp_path, 9.6, 1, dim=(2, "a")))
    with pytest.raises(KernelFault) as e:
        read(b, "fx/display:m1", CFG)
    assert e.value.code is ErrorCode.E_SCALE_MISMATCH


def test_unit_is_read_by_ocr(tmp_path: Path) -> None:
    b = load_bundle(_lcd(tmp_path, 9.6, 1, unit="MW"))
    assert unit_of(b, "fx/display:m1", CFG) == 1e3


@pytest.mark.parametrize("lit", [1, 6, 10])
def test_bar_reads_lit_cells_between_end_labels(tmp_path: Path, lit: int) -> None:
    b = load_bundle(_bar(tmp_path, lit))
    (v, tol), _ = read(b, "fx/display:m1", CFG)
    assert v == pytest.approx(5.0 * lit) and tol == pytest.approx(2.5)


def test_bar_half_lit_cell_is_a_fault(tmp_path: Path) -> None:
    b = load_bundle(_bar(tmp_path, 6, dim=5))
    with pytest.raises(KernelFault):
        read(b, "fx/display:m1", CFG)
