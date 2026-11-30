"""Circuit-board TaskPlugin: a tangle drawn as copper traces on a two-layer PCB. Untrusted code.

The scene is a tangle braid scene (same braid words, strip layout, claims, questions and twins)
drawn as flat tinned or gold traces on a solder-mask green board. Edge-connector pins on the left
carry letters, chip pins on the right carry numbers, and where two traces cross the bottom-layer
trace shows a short gap (the tangle halo). Labels sit on pale silkscreen plates that are part of
the label object, so OCR reads dark glyphs on a light ground. Board furniture (connector shell,
chip body, mounting holes, vias, silkscreen frame) is registered as `decor` so its ink is explained
to the witness. The kernel re-derives every answer from the masks and OCR as for any tangle.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from knotwork.knotcore.contracts import (
    DifficultySpec,
    Family,
    FaultCode,
    QuestionProgram,
    RenderManifest,
    SceneIR,
)
from knotwork.knotcore.seeds import SeedTree
from knotwork.plugins.difficulty import adjust_profile, finalize_scene
from knotwork.plugins.tangle.plugin import TanglePlugin, lay_of
from knotwork.plugins.tangle.render import (
    add_terminal_labels,
    draw_cables,
    halo_mask,
    hex_rgb,
    unit,
)
from knotwork.render import realism
from knotwork.render.canvas import LayeredCanvas, make_canvas

RGB = tuple[int, int, int]
PREFIX = "tangle"  # terminal ids stay tangle's, so programs and claims are reused unchanged
#: overrides of the tangle profile section: a strip-only board of 5-12 traces
PCB_DEFAULTS: dict[str, Any] = {
    "strands": [5, 12],
    "braid_length": [6, 16],
    "identity_slots": [2, 3],
    "r2_distractor_pairs": [0, 2],
    "layouts": {"strip": 1.0},
    "styles": {"flat": 1.0},
    "color_regimes": {"mono": 0.7, "partial": 0.3},
    "benchmark_color_regimes": ["mono"],
    "stroke_px": [7, 9],
    "jitter_amp_px": [0, 10],
    "families": {"T1_TRACE": 0.4, "T2_CROSS": 0.3, "T3_ONTOP": 0.3},
    "t2_target_count": [0, 6],
}
#: solder-mask greens (and one blue board); copper finishes keep >= 0.3 luminance contrast on them
BOARDS: tuple[RGB, ...] = ((22, 92, 54), (18, 80, 48), (26, 100, 62), (20, 58, 104))
FINISHES = {"tinned": "#CDCDC3", "gold": "#D8AE48"}
PLATE: RGB = (236, 236, 226)
SILK: RGB = (226, 230, 222)
CHIP: RGB = (30, 31, 34)
PIN: RGB = (178, 180, 176)
VIA_RING: RGB = (196, 184, 120)
RESAMPLES = 24
PROMPTS = {
    Family.T1_TRACE: "The image shows a two-layer circuit board. Copper traces run from the lettered "
    "edge-connector pins on the left to the numbered chip pins on the right. Where two traces cross, "
    "the one on the bottom layer is drawn with a short gap. Follow the trace that starts at connector "
    "pin {S}. At which numbered chip pin does it end?",
    Family.T2_CROSS: "The image shows a two-layer circuit board with copper traces from lettered "
    "connector pins to numbered chip pins. Follow the trace from connector pin {S} along its whole "
    "length. How many times does it cross another trace?",
    Family.T3_ONTOP: "The image shows a two-layer circuit board. Where two traces cross, the bottom-layer "
    "trace is drawn with a short gap and the top-layer trace runs unbroken. The traces from connector "
    "pins {A} and {B} cross {m} time(s). At crossing number {k} of these, counting along trace {A} from "
    "its start, which trace is on the top layer?",
}


def pcb_section(profile: dict[str, Any]) -> dict[str, Any]:
    """The tangle section, then the PCB defaults, then the profile's own `pcb` keys."""
    own: dict[str, Any] = copy.deepcopy(profile["tangle"])
    own.update(copy.deepcopy(PCB_DEFAULTS))
    own.update(copy.deepcopy(profile.get("pcb") or {}))
    return own


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class PcbPlugin(TanglePlugin):
    name = "pcb"
    version = "1.0.0"

    # ------------------------------------------------------------------ scene
    def sample_scene(
        self, seeds: SeedTree, profile: dict[str, Any], difficulty: DifficultySpec | None = None
    ) -> SceneIR:
        prof = dict(profile, tangle=pcb_section(profile))
        if difficulty is not None:
            prof = adjust_profile("tangle", prof, difficulty)
        for k in range(RESAMPLES):
            at = seeds if k == 0 else seeds.child("pcb_resample", k)
            scene = self._sample(at, prof)
            pay = scene.payload
            if pay["layout"]["kind"] != "strip":
                continue
            self._boardify(pay, at.child("board").rng())
            scene.params.update(finish=pay["finish"], traces=pay["n"])
            return finalize_scene(scene, difficulty)
        raise RuntimeError(f"no strip board in {RESAMPLES} resamples ({seeds.path_str})")

    @staticmethod
    def _boardify(pay: dict[str, Any], rng: np.random.Generator) -> None:
        """Turn a sampled strip tangle into a board in place: finishes, board colour, vias."""
        n = int(pay["n"])
        if pay["color_regime"] == "mono":
            finish = sorted(FINISHES)[int(rng.integers(len(FINISHES)))]
            cols = [FINISHES[finish]] * n
        else:
            finish = "mixed"
            cols = [FINISHES[sorted(FINISHES)[int(rng.integers(2))]] for _ in range(n)]
            pay["color_regime"] = "partial"
        pay["finish"] = finish
        pay["colors"] = [list(hex_rgb(h)) for h in cols]
        pay["style"] = "flat"
        pay["render"]["background_rgb"] = list(BOARDS[int(rng.integers(len(BOARDS)))])
        pay["relief"] = []
        pay["vias"] = [
            [float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))] for _ in range(40)
        ]

    # ------------------------------------------------------------------ twins
    def nuisance_twin(self, scene: SceneIR, program: QuestionProgram, seeds: SeedTree) -> SceneIR:
        """The tangle nuisance twin (new jitter, lighting, a free crossing), then put back on a board
        of another colour, with the other copper finish on a single-finish board."""
        twin = super().nuisance_twin(scene, program, seeds)
        pay, rng = copy.deepcopy(twin.payload), seeds.child("board").rng()
        old = list(scene.payload["render"]["background_rgb"])
        boards = [b for b in BOARDS if list(b) != old]
        pay["style"] = "flat"
        pay["render"]["background_rgb"] = list(boards[int(rng.integers(len(boards)))])
        if pay["finish"] in FINISHES:
            pay["finish"] = next(f for f in sorted(FINISHES) if f != pay["finish"])
            pay["colors"] = [list(hex_rgb(FINISHES[pay["finish"]]))] * int(pay["n"])
        return SceneIR(plugin=twin.plugin, plugin_version=twin.plugin_version, seed_path=twin.seed_path,
                       params=dict(twin.params, finish=pay["finish"]), payload=pay)  # fmt: skip

    # ------------------------------------------------------------------ render
    def render(
        self, scene: SceneIR, out_dir: Path, fault: FaultCode | None = None
    ) -> RenderManifest:
        pay = scene.payload
        c = make_canvas(pay["render"])
        lay = lay_of(pay)
        paths, crossings = lay.paths, lay.crossings
        n, width = int(pay["n"]), float(pay["stroke"])
        if not pay.get("plain"):
            draw_board(c, pay, paths)
        colors = [tuple(x) for x in pay["colors"]]
        ids = draw_cables(c, PREFIX, paths, crossings, colors, width, "flat", sleeves=False)
        for k, p in enumerate(paths):  # round copper pads at both ends (part of the trace)
            for end in (p[0], p[-1]):
                c.disk(ids[k], (float(end[0]), float(end[1])), 0.95 * width)
        starts = [paths[s][0] for s in range(n)]
        s_out = [-unit(paths[s][1] - paths[s][0]) for s in range(n)]
        perm = pay["perm"]
        ends = [paths[perm[j]][-1] for j in range(n)]
        e_out = [unit(paths[perm[j]][-1] - paths[perm[j]][-2]) for j in range(n)]
        labels = list(pay["start_labels"])
        terms = add_terminal_labels(
            c, PREFIX, "start", starts, s_out, labels, labels, plate_rgb=PLATE
        )
        ends_l = list(pay["end_labels"])
        terms += add_terminal_labels(c, PREFIX, "end", ends, e_out, ends_l, ends_l, plate_rgb=PLATE)
        realism.add_surface(c, pay["surface"], ("label",), lambda cv: halo_mask(crossings, cv.size))
        return c.finish(out_dir, self.name, terminals=terms)

    # ------------------------------------------------------------------ questions
    def _question(self, scene: SceneIR, seeds: SeedTree, family: Family) -> QuestionProgram:
        program = super()._question(scene, seeds, family)
        old = program.text.split("\nEnd your reply")
        fmt = "\nEnd your reply" + old[1] if len(old) > 1 else ""
        args = program.steps[0].args
        pay = scene.payload
        if family is Family.T3_ONTOP:
            a, b = (str(x).rsplit("_", 1)[1] for x in args[:2])
            k = int(args[2]) if len(args) > 2 else 0
            m = int(program.difficulty.get("m", 0)) or _pair_count(pay, a, b)
            text = PROMPTS[family].format(A=a, B=b, m=m, k=k + 1)
        else:
            text = PROMPTS[family].format(S=str(args[0]).rsplit("_", 1)[1])
        pid = program.program_id.replace("tangle/", f"{self.name}/", 1)
        return program.model_copy(update={"text": text + fmt, "program_id": pid})


def _pair_count(pay: dict[str, Any], a: str, b: str) -> int:
    from knotwork.plugins.tangle import braid
    from knotwork.plugins.tangle.plugin import word_of

    labels = list(pay["start_labels"])
    return len(braid.pair_crossings(int(pay["n"]), word_of(pay), labels.index(a), labels.index(b)))


# ---------------------------------------------------------------------- board furniture
def _clear(p: tuple[float, float], paths: list[np.ndarray], reach: float) -> bool:
    return all(float(np.min(np.hypot(q[:, 0] - p[0], q[:, 1] - p[1]))) > reach for q in paths)


def draw_board(c: LayeredCanvas, pay: dict[str, Any], paths: list[np.ndarray]) -> None:
    """Connector shell left of the start labels, chip body right of the end labels, silkscreen
    frame, mounting holes and a scatter of vias kept clear of every trace (decor objects)."""
    size, width = float(c.size), float(pay["stroke"])
    xs = [float(p[0, 0]) for p in paths]
    xe = [float(p[-1, 0]) for p in paths]
    ys = [float(p[0, 1]) for p in paths] + [float(p[-1, 1]) for p in paths]
    top, bot = min(ys) - 40.0, max(ys) + 40.0
    shell = c.new_object("pcb/decor:connector", "decor", (60, 60, 64))
    x1 = min(xs) - 72.0
    if x1 > 30.0:
        c.polygon(shell, _rect(max(x1 - 28.0, 6.0), top, x1, bot), beauty_rgb=(58, 58, 62))
        c.text(shell, (max(x1 - 14.0, 20.0), top - 16.0), "J1", 18, beauty_rgb=SILK)
    chip = c.new_object("pcb/decor:chip", "decor", CHIP)
    x0 = max(xe) + 72.0
    if x0 < size - 30.0:
        c.polygon(chip, _rect(x0, top, min(x0 + 90.0, size - 6.0), bot), beauty_rgb=CHIP)
        c.disk(chip, (x0 + 14.0, top + 14.0), 5.0, beauty_rgb=(70, 72, 76))
        c.text(chip, (min(x0 + 45.0, size - 40.0), top - 16.0), "U1", 18, beauty_rgb=SILK)
    for k, (hx, hy) in enumerate(
        ((26.0, 26.0), (size - 26.0, 26.0), (26.0, size - 26.0), (size - 26.0, size - 26.0))
    ):
        hole = c.new_object(f"pcb/decor:hole{k}", "decor", VIA_RING)
        c.disk(hole, (hx, hy), 13.0, beauty_rgb=VIA_RING)
        c.disk(hole, (hx, hy), 7.0, beauty_rgb=(12, 12, 12), mask=False, idbuf=False)
    lo_x, hi_x = min(xs) + 20.0, max(xe) - 20.0
    placed: list[tuple[float, float]] = []
    for k, (u, v) in enumerate(pay.get("vias", [])):
        p = (lo_x + u * (hi_x - lo_x), 60.0 + v * (size - 120.0))
        if not _clear(p, paths, 3.0 * width + 8.0) or any(
            np.hypot(p[0] - q[0], p[1] - q[1]) < 40.0 for q in placed
        ):
            continue
        via = c.new_object(f"pcb/decor:via{k}", "decor", VIA_RING)
        c.disk(via, p, 5.0, beauty_rgb=VIA_RING)
        c.disk(via, p, 2.2, beauty_rgb=(14, 14, 14), mask=False, idbuf=False)
        placed.append(p)


def fault_effective(scene: SceneIR, fault: FaultCode) -> bool:
    """The PCB board declares no fault hooks of its own (the tangle faults cover the traces)."""
    del scene, fault
    return False


PLUGIN = PcbPlugin()
