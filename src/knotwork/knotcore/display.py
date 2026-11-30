"""Digital instruments from pixels: 7-segment and LED-bar READ, unit-normalised READ_ALL, BYPASS.

Invariants: a 7-segment digit is decoded from the beauty luminance of fixed segment cores in each
declared cell, against the glass luminance around the cells (never from plugin text); a bar value is
the count of lit cells, which must be contiguous from the first cell, scaled between OCR-read end
labels; units are OCR-read labels mapped by a kernel table; anything in between lit and dark is a
fault, never a guess.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from knotwork.knotcore.contracts import DisplayEntry, DisplayStyle, ErrorCode
from knotwork.knotcore.gauge import gauge_of
from knotwork.knotcore.gauge import read as dial_read
from knotwork.knotcore.io import Bundle, KernelFault
from knotwork.knotcore.ocr import label_text
from knotwork.knotcore.topo import label_of, trace

#: segment cores (centre x, centre y, half width, half height) as fractions of the cell box; the
#: digit occupies x < 0.78 and the decimal point sits bottom right
CORES: dict[str, tuple[float, float, float, float]] = {
    "a": (0.39, 0.075, 0.13, 0.022), "b": (0.69, 0.29, 0.03, 0.09), "c": (0.69, 0.71, 0.03, 0.09),
    "d": (0.39, 0.925, 0.13, 0.022), "e": (0.09, 0.71, 0.03, 0.09), "f": (0.09, 0.29, 0.03, 0.09),
    "g": (0.39, 0.50, 0.13, 0.022), "p": (0.90, 0.925, 0.035, 0.022),
    "m": (0.50, 0.50, 0.25, 0.25),  # the middle of an LED bar cell
}  # fmt: skip
DIGITS = {"abcdef": "0", "bc": "1", "abdeg": "2", "abcdg": "3", "bcfg": "4", "acdfg": "5",
          "acdefg": "6", "abc": "7", "abcdefg": "8", "abcdfg": "9", "": " "}  # fmt: skip
#: luminance above the glass: lit at or above LIT, unlit (ghost) at or below DARK, else a fault
LIT, DARK = 0.20, 0.09
#: power units printed beside an instrument, as multiples of kW (OCR text upper-cased)
UNIT_KW = {"W": 1e-3, "KW": 1.0, "MW": 1e3}


def display(b: Bundle, did: str) -> DisplayEntry:
    for d in b.manifest.displays:
        if d.display_id == did:
            return d
    raise KernelFault(ErrorCode.E_TRACE_NO_TERMINAL, f"unknown display {did}")


def _states(b: Bundle, d: DisplayEntry, names: str) -> tuple[list[str], dict[str, Any]]:
    """Per cell, the string of lit core names (and the glass level), or a fault if any is unclear."""
    win = b.masks[d.window_obj].copy()
    for c in d.cells:
        win[max(c.y0, 0) : c.y1, max(c.x0, 0) : c.x1] = False
    if not win.any():
        raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{d.display_id}: no glass around the cells")
    glass = float(np.percentile(b.lum[win], 25))  # the glass, not the lighter frame ring
    lit: list[str] = []
    for c in d.cells:
        w, h, on = c.x1 - c.x0, c.y1 - c.y0, ""
        for s in names:
            fx, fy, hx, hy = CORES[s]
            x0, x1 = int(c.x0 + (fx - hx) * w), int(c.x0 + (fx + hx) * w) + 1
            y0, y1 = int(c.y0 + (fy - hy) * h), int(c.y0 + (fy + hy) * h) + 1
            patch = b.lum[max(y0, 0) : y1, max(x0, 0) : x1]
            rise = float(patch.mean()) - glass if patch.size else 0.0
            if DARK < rise < LIT or not patch.size:
                raise KernelFault(
                    ErrorCode.E_SCALE_MISMATCH, f"{d.display_id}: segment {s} unclear"
                )
            on += s if rise >= LIT else ""
        lit.append(on)
    return lit, {"glass": glass, "lit": lit}


def unit(b: Bundle, oid: int | None, cfg: dict[str, Any]) -> float:
    if oid is None:
        return 1.0
    text = label_text(b, oid, cfg)[0].strip().upper()
    if text not in UNIT_KW:
        raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"unknown unit {text!r}")
    return UNIT_KW[text]


def read_display(b: Bundle, did: str, cfg: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    """[value, tolerance]: half the last digit's place (seg7) or half a bar step."""
    d = display(b, did)
    if d.style is DisplayStyle.BAR:
        lit, ev = _states(b, d, "m")
        n = sum(1 for s in lit if s)
        if not all(lit[:n]) or any(lit[n:]):
            raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{did}: lit cells not contiguous {lit}")
        if d.low_obj is None or d.high_obj is None:
            raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{did}: bar without end labels")
        ends = [label_text(b, o, cfg)[0] for o in (d.low_obj, d.high_obj)]
        if not all(e.isdigit() for e in ends):
            raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{did}: bar ends read {ends}")
        lo, hi = float(ends[0]), float(ends[1])
        step = (hi - lo) / len(lit)
        return [lo + n * step, step / 2], ev | {"lit_cells": n, "lo": lo, "hi": hi}
    lit, ev = _states(b, d, "abcdefgp")
    text, places = "", 0
    for i, on in enumerate(lit):
        seg = "".join(s for s in on if s != "p")
        if seg not in DIGITS or (DIGITS[seg] == " " and text.strip()) or ("p" in on and seg == ""):
            raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{did}: cell {i} reads {on!r}")
        text += DIGITS[seg] + ("." if "p" in on else "")
    digits = text.strip()
    if not digits or digits.count(".") > 1 or digits.endswith("."):
        raise KernelFault(ErrorCode.E_SCALE_MISMATCH, f"{did}: reads {text!r}")
    places = len(digits.split(".")[1]) if "." in digits else 0
    return [float(digits), 0.5 * 10.0**-places], ev | {"text": digits}


def read(b: Bundle, iid: str, cfg: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    """READ on a dial (gauge id) or a digital display (display id)."""
    return read_display(b, iid, cfg) if "/display:" in iid else dial_read(b, iid, cfg)


def unit_of(b: Bundle, iid: str, cfg: dict[str, Any]) -> float:
    if "/display:" in iid:
        return unit(b, display(b, iid).unit_obj, cfg)
    return unit(b, next(g.unit_obj for g in b.manifest.gauges if g.gauge_id == iid), cfg)


def read_all(
    b: Bundle, sockets: list[str], cfg: dict[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """[[socket label, value, tol], ...] following each socket's cable to its instrument; values in
    kW when the instrument prints a power unit (unitless instruments keep their own scale)."""
    out = []
    for s in sockets:
        iid = gauge_of(b, trace(b, s, cfg)[0], cfg)[0]
        (v, tol), k = read(b, iid, cfg)[0], unit_of(b, iid, cfg)
        out.append([label_of(b, s, cfg), v * k, tol * k])
    return out, {}


def bypass(b: Bundle, cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Label of the one labelled start whose cable ends at a plain end terminal, not an instrument
    port (E_TRACE_AMBIGUOUS if several do, E_TRACE_NO_TERMINAL if none)."""
    hits = []
    for t in b.manifest.terminals:
        if t.role == "start" and t.label_obj is not None:
            end = b.terminal(trace(b, t.terminal_id, cfg)[1]["end_terminal"])
            if end.role == "end":
                hits.append(label_of(b, t.terminal_id, cfg))
    if len(hits) != 1:
        code = ErrorCode.E_TRACE_AMBIGUOUS if hits else ErrorCode.E_TRACE_NO_TERMINAL
        raise KernelFault(code, f"bypassing feeders: {hits}")
    return hits[0], {"bypass": hits[0]}
