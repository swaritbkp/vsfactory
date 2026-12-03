"""Meter-board TaskPlugin: lettered feeders cabled through a tangle to a mix of instruments.

Each feeder ends at an analogue dial, a 7-segment LCD or an LED bar meter, each printing its own
power unit (W, kW or MW). The board reuses the panel's braid, routing and dial machinery; only the
instruments, their units and the questions are new. Untrusted like every plugin: the kernel reads
dials from needles, LCDs from lit segments, bars from lit cells and units by OCR (SPEC D-52).

Families
* P1_READ_TRACE: the reading of the instrument at the end of one feeder, in its own unit;
* P3_ARGMAX_PORT: the feeder whose instrument shows the most power once units are compared;
* P6_BYPASS: every feeder is lettered and exactly one ends at a blank pad instead of a meter.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from knotwork.knotcore.contracts import (
    Answer,
    AnswerType,
    Claim,
    ClaimSet,
    DifficultySpec,
    Family,
    FaultCode,
    Op,
    PixelBox,
    QuestionProgram,
    RenderManifest,
    SceneIR,
    TerminalEntry,
)
from knotwork.knotcore.seeds import SeedTree
from knotwork.plugins.difficulty import adjust_profile, finalize_scene, restress, with_difficulty
from knotwork.plugins.gauge.plugin import (
    float_answer,
    restyle_dial,
    values_for,
)
from knotwork.plugins.gauge.render import bezel_width, draw_dial
from knotwork.plugins.meterboard import displays
from knotwork.plugins.panel import compose
from knotwork.plugins.panel.plugin import (
    ENCLOSURES,
    PanelPlugin,
    TwinUnavailable,
    _letter,
    _scene,
    enclosure,
    strand_gauge,
)
from knotwork.plugins.tangle import braid
from knotwork.plugins.tangle.plugin import _pick
from knotwork.plugins.tangle.render import (
    LABEL_RGB,
    add_terminal_labels,
    draw_cables,
    halo_mask,
    unit,
)
from knotwork.render import realism
from knotwork.render.canvas import make_canvas

PREFIX = "meterboard"
#: power units as multiples of kW (the kernel holds the same table, `knotcore.display.UNIT_KW`)
UNIT_KW = {"W": 1e-3, "kW": 1.0, "MW": 1e3}
#: defaults of the `meterboard` profile section
METER_DEFAULTS: dict[str, Any] = {
    "meters": [2, 4],
    "extra_strands": [0, 2],
    "instrument_mix": {"dial": 0.34, "seg7": 0.33, "bar": 0.33},
    "mixed_board": True,  # at least two instrument kinds on every board with two or more meters
    "seg7_units": {"W": 0.3, "kW": 0.45, "MW": 0.25},
    "bar_full_scale": [50, 100],
    "bar_cells": 10,
    "argmax_min_margin_tol": 3.0,
    "families": {"P1_READ_TRACE": 0.4, "P3_ARGMAX_PORT": 0.3, "P6_BYPASS": 0.3},
}
#: fault M16: the unit printed on the first meter instead of its true unit
WRONG_UNIT = {"W": "MW", "kW": "W", "MW": "kW"}
#: 7-segment formats per unit: (decimal places, smallest, largest shown value); 4 digit cells
SEG7 = {"W": (0, 300, 9800), "kW": (1, 1.0, 99.5), "MW": (3, 0.004, 0.098)}
SEG7_CELLS = 4
COLOURS = ("red", "green", "amber")
PROMPTS = {
    Family.P1_READ_TRACE: "This control board has lettered feeder cables that run through a tangle to "
    "power meters: analogue dials, 7-segment LCDs and LED bar meters. Follow the cable from feeder {S} "
    "to the meter it is plugged into. What does that meter read, in the unit printed beside it? "
    "(On an LED bar, each lit segment is one equal step from the left end value toward the right "
    "end value.)",
    Family.P3_ARGMAX_PORT: "This control board has lettered feeder cables that run through a tangle to "
    "power meters (analogue dials, 7-segment LCDs and LED bar meters). Each meter prints its own unit: "
    "W, kW or MW. Which feeder is connected to the meter showing the most power? Compare the readings "
    "in one common unit. (On an LED bar, each lit segment is one equal step from the left end value "
    "toward the right end value.)",
    Family.P6_BYPASS: "This control board has lettered feeder cables that run through a tangle. Every "
    "feeder should end at a power meter, but exactly one of them bypasses metering and ends at a "
    "blank pad. Which feeder bypasses the meters?",
}
FORMAT = {
    AnswerType.FLOAT: "ANSWER: <number>",
    AnswerType.LABEL: "ANSWER: <feeder letter>",
}


def meter_section(profile: dict[str, Any]) -> dict[str, Any]:
    own = copy.deepcopy(METER_DEFAULTS)
    own.update(copy.deepcopy(profile.get(PREFIX) or {}))
    return own


def feeder_tid(label: str) -> str:
    return f"{PREFIX}/terminal:start_{label}"


def instrument_id(pay: dict[str, Any], i: int) -> str:
    kind = pay["instruments"][i]["kind"]
    return f"{PREFIX}/gauge:g{i + 1}" if kind == "dial" else f"{PREFIX}/display:g{i + 1}"


def kw(inst: dict[str, Any]) -> float:
    return float(inst["shown"]) * UNIT_KW[str(inst["unit"])]


def resolution_kw(inst: dict[str, Any], dial_tol: float) -> float:
    """Generator-side estimate of the kernel tolerance of an instrument, in kW."""
    if inst["kind"] == "dial":
        step = dial_tol
    elif inst["kind"] == "bar":
        step = 0.5 * float(inst["bar_hi"]) / int(inst["cells"])
    else:
        step = 0.5 * 10.0 ** -int(inst["places"])
    return step * UNIT_KW[str(inst["unit"])]


def _round_shown(v: float, places: int) -> float:
    return float(round(v, places)) if places else float(int(round(v)))


def sample_shown(rng: np.random.Generator, inst: dict[str, Any], dial: dict[str, Any], tol: float,
                 below_kw: float | None = None) -> bool:  # fmt: skip
    """Draw the shown value of ``inst`` (optionally below ``below_kw`` kW); False if impossible."""
    if inst["kind"] == "dial":
        cap = None if below_kw is None else below_kw / UNIT_KW[inst["unit"]]
        vals = [v for v in values_for(dial, tol) if cap is None or v < cap]
        if not vals:
            return False
        inst["shown"] = float(vals[int(rng.integers(len(vals)))])
        dial["value"] = inst["shown"]
        return True
    if inst["kind"] == "bar":
        step = float(inst["bar_hi"]) / int(inst["cells"])
        top = (
            int(inst["cells"])
            if below_kw is None
            else int((below_kw / UNIT_KW[inst["unit"]] - 1e-9) // step)
        )
        top = min(top, int(inst["cells"]))
        if top < 1:
            return False
        inst["lit"] = int(rng.integers(1, top + 1))
        inst["shown"] = float(inst["lit"] * step)
        return True
    places, lo, hi = SEG7[inst["unit"]]
    if below_kw is not None:
        hi = min(hi, below_kw / UNIT_KW[inst["unit"]] - 2 * 10.0**-places)
    if hi < lo:
        return False
    inst["shown"] = _round_shown(float(rng.uniform(lo, hi)), places)
    return True


def leader_ok(pay: dict[str, Any], tol: float, margin_k: float) -> bool:
    """The top two feeder powers differ by more than margin_k x their summed tolerances."""
    ranked = sorted((kw(pay["instruments"][g]), resolution_kw(pay["instruments"][g], tol))
                    for g in strand_gauge(pay).values())  # fmt: skip
    if len(ranked) < 2:
        return True
    (v2, t2), (v1, t1) = ranked[-2], ranked[-1]
    return v1 - v2 > margin_k * (t1 + t2)


def feeder_values(pay: dict[str, Any]) -> list[tuple[str, float]]:
    return [
        (pay["sockets"][str(s)], kw(pay["instruments"][g]))
        for s, g in sorted(strand_gauge(pay).items())
    ]


def dim_target(pay: dict[str, Any]) -> int | None:
    """Fault M15: the queried meter if it is digital, else the first digital meter."""
    digital = [i for i, x in enumerate(pay["instruments"]) if x["kind"] != "dial"]
    if not digital:
        return None
    t = target_index(pay) if pay.get("target") else None
    return t if t in digital else digital[0]


def target_index(pay: dict[str, Any]) -> int:
    strand = next(int(s) for s, lab in pay["sockets"].items() if lab == pay["target"])
    return strand_gauge(pay)[strand]


class MeterboardPlugin(PanelPlugin):
    name = PREFIX
    version = "1.0.0"
    families = (Family.P1_READ_TRACE, Family.P3_ARGMAX_PORT, Family.P6_BYPASS)  # type: ignore[assignment]

    # ------------------------------------------------------------------ scene
    def sample_scene(
        self, seeds: SeedTree, profile: dict[str, Any], difficulty: DifficultySpec | None = None
    ) -> SceneIR:
        if difficulty is not None:
            profile = adjust_profile("panel", profile, difficulty)
        return finalize_scene(self._sample(seeds, profile), difficulty)

    def _sample(self, seeds: SeedTree, profile: dict[str, Any]) -> SceneIR:
        mprof = meter_section(profile)
        family = profile.get("_family") or Family.P1_READ_TRACE.value
        if family not in {f.value for f in self.families}:
            raise RuntimeError(f"meterboard has no {family} questions")
        extra = [1, 1] if family == Family.P6_BYPASS.value else mprof["extra_strands"]
        panel = dict(profile["panel"], gauges=list(mprof["meters"]), extra_strands=list(extra))
        layout_prof = dict(profile, panel=panel, _family=Family.P1_READ_TRACE.value)
        for k in range(24):
            at = seeds if k == 0 else seeds.child("meter_resample", k)
            scene = super()._sample(at, layout_prof)
            pay = scene.payload
            letters = list(profile["tangle"]["start_labels"])
            if self._instrument(pay, family, mprof, letters, at.child("meters").rng()):
                kinds = [i["kind"] for i in pay["instruments"]]
                scene.params.update(instruments="+".join(sorted(set(kinds))), n_meters=len(kinds),
                                    units="+".join(sorted({i["unit"] for i in pay["instruments"]})))  # fmt: skip
                return scene
        raise RuntimeError(f"no meter board for {family} in 24 resamples ({seeds.path_str})")

    @staticmethod
    def _instrument(pay: dict[str, Any], family: str, mprof: dict[str, Any], letters: list[str],
                    rng: np.random.Generator) -> bool:  # fmt: skip
        """Give every instrument slot a kind, unit and shown value for ``family``; False to resample."""
        k, tol = int(pay["k"]), float(pay["grade_tol"])
        kinds = [_pick(rng, mprof["instrument_mix"]) for _ in range(k)]
        mixable = len(mprof["instrument_mix"]) >= 2  # a holdout can leave a single kind
        if mprof.get("mixed_board", True) and mixable and k >= 2 and len(set(kinds)) == 1:
            others = [x for x in sorted(mprof["instrument_mix"]) if x != kinds[0]]
            kinds[int(rng.integers(k))] = others[int(rng.integers(len(others)))]
        insts: list[dict[str, Any]] = []
        for kind in kinds:
            inst: dict[str, Any] = {"kind": kind, "unit": "kW", "shown": 0.0, "places": 0, "cells": 0,
                                    "colour": COLOURS[int(rng.integers(len(COLOURS)))], "bar_hi": None, "lit": None}  # fmt: skip
            if kind == "seg7":
                inst["unit"] = _pick(rng, mprof["seg7_units"])
                inst["places"], inst["cells"] = SEG7[inst["unit"]][0], SEG7_CELLS
            elif kind == "bar":
                scales = list(mprof["bar_full_scale"])
                inst["bar_hi"] = int(scales[int(rng.integers(len(scales)))])
                inst["cells"] = int(mprof["bar_cells"])
            insts.append(inst)
        pay["instruments"] = insts
        for i, inst in enumerate(insts):
            if not sample_shown(rng, inst, pay["dials"][i], tol):
                return False
        pay["bypass"] = None
        if family == Family.P3_ARGMAX_PORT.value:
            margin = float(mprof["argmax_min_margin_tol"])
            order = sorted(strand_gauge(pay).values())
            win = order[int(rng.integers(len(order)))]  # the winning meter, drawn uniformly
            for _ in range(40):
                if not sample_shown(rng, insts[win], pay["dials"][win], tol):
                    return False
                cap = kw(insts[win]) - margin * 2 * max(resolution_kw(x, tol) for x in insts)
                if all(sample_shown(rng, insts[g], pay["dials"][g], tol, cap) for g in order if g != win) \
                        and leader_ok(pay, tol, margin):  # fmt: skip
                    break
            else:
                return False
            pay["target"] = None
        elif family == Family.P6_BYPASS.value:
            exits, _ = braid.compose(int(pay["n"]), [_letter(x) for x in pay["word"]])
            free = [exits[j] for j, kind in enumerate(pay["dest_kind"]) if kind == "pad"]
            if len(free) != 1:
                return False
            used = set(pay["sockets"].values())
            spare = [x for x in letters if x not in used]
            pay["bypass"] = {"strand": int(free[0]), "label": spare[int(rng.integers(len(spare)))]}
            pay["target"] = None
        return True

    # ------------------------------------------------------------------ render
    def render(
        self, scene: SceneIR, out_dir: Path, fault: FaultCode | None = None
    ) -> RenderManifest:
        pay = scene.payload
        c = make_canvas(pay["render"])
        paths, crossings, dests = compose.build_paths(pay)
        if not pay.get("plain"):
            enclosure(c, pay, [p[0] for p in paths], "POWER METERING   415 V AC")
        gauges, shows, terms = [], [], []
        dim = dim_target(pay) if fault is FaultCode.M15 else None
        for i, (d, inst) in enumerate(zip(pay["dials"], pay["instruments"], strict=True)):
            cx, cy = d["center"]
            r = float(d["radius"])
            reach = r + bezel_width(r)
            if inst["kind"] == "dial":
                g = draw_dial(c, PREFIX, dict(d, value=float(inst["shown"])))
                win, foot = g.dial_obj, (cx - reach, cy - reach, cx + reach, cy + reach)
                tag_y = cy + reach + 20.0
            else:
                w, h = self._size(inst)
                x0 = cx + reach - w if pay.get("mirror") else cx - reach
                origin = (x0, cy - h / 2.0)
                if inst["kind"] == "seg7":
                    lit = displays.seg7_text(
                        float(inst["shown"]), int(inst["places"]), int(inst["cells"])
                    )
                    weak = None
                    if dim == i:  # the first lit segment of the first lit cell fails
                        j = next(j for j, on in enumerate(lit) if on.replace("p", ""))
                        weak = (j, lit[j].replace("p", "")[0])
                    e = displays.draw_seg7(c, PREFIX, f"g{i + 1}", origin, int(inst["cells"]), lit,
                                           inst["colour"], weak)  # fmt: skip
                    tag_y = cy + h / 2.0 + 22.0
                else:
                    e = displays.draw_bar(c, PREFIX, f"g{i + 1}", origin, int(inst["cells"]), int(inst["lit"]),
                                          ("0", str(inst["bar_hi"])), LABEL_RGB,
                                          int(inst["lit"]) - 1 if dim == i else None)  # fmt: skip
                    tag_y = cy + h / 2.0 + 46.0
                win, foot = e.window_obj, (x0, cy - h / 2.0, x0 + w, cy + h / 2.0)
            hx = (foot[0] + foot[2]) / 2.0
            lab = c.new_object(f"{PREFIX}/label:meter_M{i + 1}", "label", LABEL_RGB,
                               parent=f"{PREFIX}/labels:meters", label_text=f"M{i + 1}")  # fmt: skip
            c.text(lab, (hx - 34.0, tag_y), f"M{i + 1}", 26)
            # label_text holds the kernel-normalised (upper-case) form of the printed unit
            uo = c.new_object(f"{PREFIX}/label:unit_M{i + 1}", "label", LABEL_RGB,
                              parent=f"{PREFIX}/labels:units", label_text=str(inst["unit"]).upper())  # fmt: skip
            printed = (
                WRONG_UNIT[inst["unit"]] if fault is FaultCode.M16 and i == 0 else str(inst["unit"])
            )
            c.text(uo, (hx + 34.0, tag_y), printed, 26)
            row = np.nonzero(c.mask_array(win)[int(round(cy))])[0]
            tid = f"{PREFIX}/terminal:port_g{i + 1}"
            if pay.get("mirror"):
                px0 = int(row.max()) + 1 + compose.PORT_GAP
                box = PixelBox(x0=px0, y0=int(round(cy)) - 10, x1=px0 + 20, y1=int(round(cy)) + 10)
            else:
                px1 = int(row.min()) - compose.PORT_GAP
                box = PixelBox(x0=px1 - 20, y0=int(round(cy)) - 10, x1=px1, y1=int(round(cy)) + 10)
            terms.append(TerminalEntry(terminal_id=tid, role="port", box=box, label_obj=lab))
            if inst["kind"] == "dial":
                gauges.append(g.model_copy(update={"port_terminal": tid, "unit_obj": uo}))
            else:
                shows.append(e.model_copy(update={"port_terminal": tid, "unit_obj": uo}))
        colors = [tuple(x) for x in pay["colors"]]
        draw_cables(
            c,
            PREFIX,
            paths,
            crossings,
            colors,
            float(pay["stroke"]),
            pay["style"],
            restore_crowded=True,
        )
        n = pay["n"]
        starts = [paths[s][0] for s in range(n)]
        outward = [-unit(paths[s][1] - paths[s][0]) for s in range(n)]
        names = [self._feeder(pay, s) or f"x{s}" for s in range(n)]
        texts = [self._feeder(pay, s) for s in range(n)]
        terms += add_terminal_labels(c, PREFIX, "start", starts, outward, names, texts)
        pads = [j for j, kind in enumerate(pay["dest_kind"]) if kind == "pad"]
        terms += add_terminal_labels(c, PREFIX, "end", [np.asarray(dests[j]) for j in pads],
                                     [np.array([-1.0 if pay.get("mirror") else 1.0, 0.0])] * len(pads),
                                     [f"pad{j}" for j in pads], [None] * len(pads))  # fmt: skip
        realism.add_surface(c, pay["surface"], ("label", "needle", "display"),
                            lambda cv: halo_mask(crossings, cv.size))  # fmt: skip
        return c.finish(out_dir, self.name, terminals=terms, gauges=gauges, displays=shows)

    @staticmethod
    def _size(inst: dict[str, Any]) -> tuple[float, float]:
        if inst["kind"] == "seg7":
            n = int(inst["cells"])
            w = n * displays.CELL_W + (n - 1) * displays.CELL_GAP
            return w + 2 * displays.PAD, displays.CELL_H + 2 * displays.PAD
        n = int(inst["cells"])
        w = n * displays.BAR_W + (n - 1) * displays.BAR_GAP
        return w + 2 * displays.PAD, displays.BAR_H + 2 * displays.PAD

    @staticmethod
    def _feeder(pay: dict[str, Any], s: int) -> str | None:
        if pay.get("bypass") and int(pay["bypass"]["strand"]) == s:
            return str(pay["bypass"]["label"])
        got = pay["sockets"].get(str(s))
        return None if got is None else str(got)

    # ------------------------------------------------------------------ claims / questions
    def claims(self, scene: SceneIR) -> ClaimSet:
        pay = scene.payload
        n, word = pay["n"], [_letter(x) for x in pay["word"]]
        exits, _ = braid.compose(n, word)
        names = [self._feeder(pay, s) or f"x{s}" for s in range(n)]
        counts = braid.crossing_counts(n, word)
        out: list[Claim] = []
        for j, s in enumerate(exits):
            g = pay["dest_gauge"][j]
            end = f"M{g + 1}" if g >= 0 else f"{PREFIX}/terminal:end_pad{j}"
            out.append(Claim(claim_id=f"trace_{names[s]}", op=Op.TRACE, args=[feeder_tid(names[s])],
                             expected=_label(end)))  # fmt: skip
        for s in range(n):
            out.append(Claim(claim_id=f"cross_{names[s]}", op=Op.CROSS, args=[feeder_tid(names[s]), "*"],
                             expected=_int(counts[s])))  # fmt: skip
            for b in range(s + 1, n):
                for k, x in enumerate(braid.pair_crossings(n, word, s, b)):
                    top = self._feeder(pay, x.over) or f"{PREFIX}/terminal:start_x{x.over}"
                    out.append(Claim(claim_id=f"ontop_{names[s]}_{names[b]}_{k}", op=Op.ONTOP,
                                     args=[feeder_tid(names[s]), feeder_tid(names[b]), k], expected=_label(top)))  # fmt: skip
        for i, inst in enumerate(pay["instruments"]):
            out.append(Claim(claim_id=f"read_g{i + 1}", op=Op.READ, args=[instrument_id(pay, i)],
                             expected=float_answer(float(inst["shown"]))))  # fmt: skip
        if pay.get("bypass"):
            out.append(
                Claim(
                    claim_id="bypass",
                    op=Op.BYPASS,
                    args=[],
                    expected=_label(pay["bypass"]["label"]),
                )
            )
        return ClaimSet(plugin=self.name, claims=out)

    def questions(self, scene: SceneIR, seeds: SeedTree, family: Family) -> QuestionProgram:
        pay = scene.payload
        return with_difficulty(
            self._program(pay, family, f"{PREFIX}/{family.value}/{seeds.digest()[:16]}"), pay
        )

    def twin_question(self, scene: SceneIR, base: QuestionProgram) -> QuestionProgram:
        pay = scene.payload
        return with_difficulty(self._program(pay, base.family, base.program_id), pay)

    def _program(self, pay: dict[str, Any], family: Family, pid: str) -> QuestionProgram:
        feeders = sorted(x for x in (self._feeder(pay, s) for s in range(int(pay["n"]))) if x)
        if family is Family.P1_READ_TRACE:
            steps = [{"step_id": "s0", "op": "TRACE", "args": [feeder_tid(pay["target"])]},
                     {"step_id": "s1", "op": "GAUGE_OF", "args": ["$s0"]},
                     {"step_id": "s2", "op": "READ", "args": ["$s1"]}]  # fmt: skip
            at, options = AnswerType.FLOAT, None
        elif family is Family.P3_ARGMAX_PORT:
            sockets = sorted(pay["sockets"].values())
            steps = [{"step_id": "s0", "op": "READ_ALL", "args": [feeder_tid(s) for s in sockets]},
                     {"step_id": "s1", "op": "ARGMAX", "args": ["$s0"]}]  # fmt: skip
            at, options = AnswerType.LABEL, sockets
        elif family is Family.P6_BYPASS:
            steps, at, options = (
                [{"step_id": "s0", "op": "BYPASS", "args": []}],
                AnswerType.LABEL,
                feeders,
            )
        else:
            raise RuntimeError(f"meterboard has no {family.value} questions")
        text = PROMPTS[family].format(S=pay.get("target"))
        kinds = [i["kind"] for i in pay["instruments"]]
        return QuestionProgram(program_id=pid, family=family, steps=steps, answer_type=at,  # type: ignore[arg-type]
                               text=f"{text}\nEnd your reply with a final line of the form '{FORMAT[at]}'.",
                               options=options, difficulty={"n_gauges": float(len(kinds)), "n_strands": float(pay["n"]),
                                                            "n_digital": float(sum(k != "dial" for k in kinds))})  # fmt: skip

    # ------------------------------------------------------------------ answers
    def symbolic_answer(self, scene: SceneIR, program: QuestionProgram) -> Answer:
        pay = scene.payload
        if program.family is Family.P3_ARGMAX_PORT:
            return _label(max(feeder_values(pay), key=lambda t: t[1])[0])
        if program.family is Family.P6_BYPASS:
            return _label(str(pay["bypass"]["label"]))
        return float_answer(float(pay["instruments"][target_index(pay)]["shown"]))

    # ------------------------------------------------------------------ twins
    def causal_twin(
        self, scene: SceneIR, program: QuestionProgram, seeds: SeedTree
    ) -> tuple[SceneIR, str]:
        pay, rng = copy.deepcopy(scene.payload), seeds.rng()
        tol, fam = float(pay["grade_tol"]), program.family
        if fam is Family.P6_BYPASS:
            # swap the bypass letter with a metered feeder's letter: only two labels change
            strands = sorted(pay["sockets"])
            s = strands[int(rng.integers(len(strands)))]
            old = pay["bypass"]["label"]
            pay["bypass"]["label"], pay["sockets"][s] = pay["sockets"][s], old
            return _scene(scene, pay), f"bypass {old} -> {pay['bypass']['label']}"
        if fam is Family.P3_ARGMAX_PORT:
            margin = float(meter_section({}).get("argmax_min_margin_tol", 3.0))
            lead = max(feeder_values(pay), key=lambda t: t[1])[0]
            for _ in range(60):
                g = sorted(strand_gauge(pay).values())[int(rng.integers(pay["k"]))]
                trial = copy.deepcopy(pay)
                if sample_shown(rng, trial["instruments"][g], trial["dials"][g], tol) and leader_ok(trial, tol, margin) \
                        and max(feeder_values(trial), key=lambda t: t[1])[0] != lead:  # fmt: skip
                    return _scene(scene, trial), f"g{g + 1} -> {trial['instruments'][g]['shown']:g}"
            raise TwinUnavailable("argmax cannot be flipped")
        i = target_index(pay)
        inst, old = pay["instruments"][i], float(pay["instruments"][i]["shown"])
        for _ in range(60):
            if sample_shown(rng, inst, pay["dials"][i], tol) and abs(kw(inst) - old * UNIT_KW[inst["unit"]]) \
                    >= 5 * resolution_kw(inst, tol):  # fmt: skip
                return _scene(scene, pay), f"g{i + 1} {old:g} -> {inst['shown']:g}"
        raise TwinUnavailable("no admissible new reading")

    def nuisance_twin(self, scene: SceneIR, program: QuestionProgram, seeds: SeedTree) -> SceneIR:
        pay, rng = copy.deepcopy(scene.payload), seeds.rng()
        pay["style"] = "harness" if pay["style"] == "schematic" else "schematic"
        for d in pay["dials"]:
            restyle_dial(d, rng)
        for inst in pay["instruments"]:
            inst["colour"] = [x for x in COLOURS if x != inst["colour"]][int(rng.integers(2))]
        pay["surface"] = realism.sample_surface(rng, "brushed")
        tints = [t for t in ENCLOSURES if list(t) != pay["render"]["background_rgb"]]
        pay["render"]["background_rgb"] = list(tints[int(rng.integers(len(tints)))])
        restress(self.name, pay)
        return _scene(scene, pay)


def _label(v: str) -> Answer:
    return Answer(type=AnswerType.LABEL, value=v, canonical=v)


def _int(v: int) -> Answer:
    return Answer(type=AnswerType.INT, value=int(v), canonical=str(int(v)))


def fault_effective(scene: SceneIR, fault: FaultCode) -> bool:
    pay = scene.payload
    if fault is FaultCode.M15:
        return dim_target(pay) is not None
    return fault is FaultCode.M16


PLUGIN = MeterboardPlugin()
