"""Digital instrument faces: a 7-segment LCD and an LED bar, drawn as one `display` object each.

The window object's mask is the whole housing; segments and LEDs are beauty-only ink inside it, so
the kernel has to decide lit from unlit from pixels (SPEC D-52). Segment shapes cover the
kernel's sampling cores (`knotcore.display.CORES`) with margin on every side; unlit segments are
drawn as faint ghosts, as on a real LCD.
"""

from __future__ import annotations

from knotwork.knotcore.contracts import DisplayEntry, DisplayStyle, PixelBox
from knotwork.render.canvas import LayeredCanvas

RGB = tuple[int, int, int]
#: segments (x0, x1, y0, y1) as fractions of the cell; horizontals are hexagons, verticals too
SEGMENTS: dict[str, tuple[float, float, float, float]] = {
    "a": (0.13, 0.65, 0.025, 0.125), "d": (0.13, 0.65, 0.875, 0.975), "g": (0.13, 0.65, 0.45, 0.55),
    "f": (0.02, 0.16, 0.10, 0.48), "b": (0.62, 0.76, 0.10, 0.48),
    "e": (0.02, 0.16, 0.52, 0.90), "c": (0.62, 0.76, 0.52, 0.90),
    "p": (0.83, 0.97, 0.875, 0.975),
}  # fmt: skip
PATTERN = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
           "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", " ": ""}  # fmt: skip
#: LCD glass, housing frame, and the lit / ghost tints per display colour
GLASS: RGB = (22, 28, 26)
FRAME: RGB = (52, 56, 60)
LIT: dict[str, RGB] = {"red": (255, 76, 44), "green": (70, 255, 120), "amber": (255, 186, 40)}
GHOST_RISE = 9  # ghost segments: glass + this (well under the kernel's DARK level)
DIM_RISE = 37  # fault M15: a failing segment half lit, between the kernel's DARK and LIT levels
CELL_W, CELL_H, CELL_GAP, PAD = 42, 76, 8, 14
BAR_W, BAR_H, BAR_GAP = 16, 34, 4


def _glass_plus(rise: int) -> RGB:
    return (GLASS[0] + rise, GLASS[1] + rise, GLASS[2] + rise)


def segment_poly(cell: PixelBox, s: str) -> list[tuple[float, float]]:
    """Hexagonal bar (pointed ends) for a segment, a square for the decimal point."""
    w, h = cell.x1 - cell.x0, cell.y1 - cell.y0
    fx0, fx1, fy0, fy1 = SEGMENTS[s]
    x0, x1, y0, y1 = cell.x0 + fx0 * w, cell.x0 + fx1 * w, cell.y0 + fy0 * h, cell.y0 + fy1 * h
    if s == "p":
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if s in "adg":
        k = (y1 - y0) / 2
        return [(x0, (y0 + y1) / 2), (x0 + k, y0), (x1 - k, y0), (x1, (y0 + y1) / 2),
                (x1 - k, y1), (x0 + k, y1)]  # fmt: skip
    k = (x1 - x0) / 2
    return [((x0 + x1) / 2, y0), (x1, y0 + k), (x1, y1 - k), ((x0 + x1) / 2, y1), (x0, y1 - k),
            (x0, y0 + k)]  # fmt: skip


def seg7_text(value: float, places: int, cells: int) -> list[str]:
    """Per-cell lit segment strings for ``value`` with ``places`` decimals, right aligned."""
    text = f"{value:.{places}f}"
    digits = text.replace(".", "")
    if len(digits) > cells:
        raise ValueError(f"{text} does not fit {cells} cells")
    dp = len(text.split(".")[0]) - 1 if "." in text else None
    out = [""] * (cells - len(digits)) + [PATTERN[ch] for ch in digits]
    if dp is not None:
        out[cells - len(digits) + dp] += "p"
    return out


def housing(
    x0: float, y0: float, inner_w: float, inner_h: float
) -> tuple[float, float, float, float]:
    return x0, y0, x0 + inner_w + 2 * PAD, y0 + inner_h + 2 * PAD


def draw_seg7(c: LayeredCanvas, prefix: str, name: str, origin: tuple[float, float], cells: int,
              lit: list[str], colour: str, dim: tuple[int, str] | None = None) -> DisplayEntry:  # fmt: skip
    """LCD with ``cells`` digit cells whose top-left housing corner is ``origin``; ``dim`` = (cell,
    segment) is drawn half lit (fault M15)."""
    inner_w = cells * CELL_W + (cells - 1) * CELL_GAP
    x0, y0, x1, y1 = housing(origin[0], origin[1], inner_w, CELL_H)
    win = c.new_object(f"{prefix}/display:{name}", "display", FRAME)
    c.polygon(win, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], beauty_rgb=FRAME)
    g = 5.0
    c.polygon(win, [(x0 + g, y0 + g), (x1 - g, y0 + g), (x1 - g, y1 - g), (x0 + g, y1 - g)],
              mask=False, idbuf=False, beauty_rgb=GLASS)  # fmt: skip
    boxes = []
    for i in range(cells):
        cx0 = int(round(x0 + PAD + i * (CELL_W + CELL_GAP)))
        cell = PixelBox(
            x0=cx0, y0=int(round(y0 + PAD)), x1=cx0 + CELL_W, y1=int(round(y0 + PAD)) + CELL_H
        )
        boxes.append(cell)
        for s in SEGMENTS:
            on = s in lit[i]
            rgb = LIT[colour] if on else _glass_plus(GHOST_RISE)
            rgb = _glass_plus(DIM_RISE) if dim == (i, s) else rgb
            c.polygon(win, segment_poly(cell, s), mask=False, idbuf=False, beauty_rgb=rgb)
    c.set_box(win, PixelBox(x0=int(x0), y0=int(y0), x1=int(x1), y1=int(y1)))
    return DisplayEntry(display_id=f"{prefix}/display:{name}", window_obj=win,
                        style=DisplayStyle.SEG7, cells=boxes)  # fmt: skip


def bar_colours(n_cells: int) -> list[str]:
    """Green, then amber, then red toward the top of the scale (as on a real LED bar)."""
    return ["green" if i < 0.6 * n_cells else "amber" if i < 0.85 * n_cells else "red"
            for i in range(n_cells)]  # fmt: skip


def draw_bar(c: LayeredCanvas, prefix: str, name: str, origin: tuple[float, float], n_cells: int,
             n_lit: int, ends: tuple[str, str], label_rgb: RGB, dim: int | None = None) -> DisplayEntry:  # fmt: skip
    """Horizontal LED bar filled from the left, end labels under its first and last cell; cell
    ``dim`` is drawn half lit (fault M15)."""
    inner_w = n_cells * BAR_W + (n_cells - 1) * BAR_GAP
    x0, y0, x1, y1 = housing(origin[0], origin[1], inner_w, BAR_H)
    win = c.new_object(f"{prefix}/display:{name}", "display", FRAME)
    c.polygon(win, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], beauty_rgb=FRAME)
    g = 5.0
    c.polygon(win, [(x0 + g, y0 + g), (x1 - g, y0 + g), (x1 - g, y1 - g), (x0 + g, y1 - g)],
              mask=False, idbuf=False, beauty_rgb=GLASS)  # fmt: skip
    boxes, cols = [], bar_colours(n_cells)
    for i in range(n_cells):
        bx0 = int(round(x0 + PAD + i * (BAR_W + BAR_GAP)))
        cell = PixelBox(
            x0=bx0, y0=int(round(y0 + PAD)), x1=bx0 + BAR_W, y1=int(round(y0 + PAD)) + BAR_H
        )
        boxes.append(cell)
        rgb = LIT[cols[i]] if i < n_lit else _glass_plus(GHOST_RISE)
        rgb = _glass_plus(DIM_RISE) if dim == i else rgb
        c.polygon(win, [(cell.x0, cell.y0), (cell.x1, cell.y0), (cell.x1, cell.y1), (cell.x0, cell.y1)],
                  mask=False, idbuf=False, beauty_rgb=rgb)  # fmt: skip
    c.set_box(win, PixelBox(x0=int(x0), y0=int(y0), x1=int(x1), y1=int(y1)))
    objs = []
    for side, text, cell in (("lo", ends[0], boxes[0]), ("hi", ends[1], boxes[-1])):
        oid = c.new_object(f"{prefix}/label:{name}_{side}", "label", label_rgb,
                           parent=f"{prefix}/display:{name}", label_text=text)  # fmt: skip
        c.text(oid, ((cell.x0 + cell.x1) / 2, y1 + 16.0), text, 20)
        objs.append(oid)
    return DisplayEntry(display_id=f"{prefix}/display:{name}", window_obj=win, style=DisplayStyle.BAR,
                        cells=boxes, low_obj=objs[0], high_obj=objs[1])  # fmt: skip
