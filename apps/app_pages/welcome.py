"""Welcome: what Knotwork is for, who it serves and the headline result, before the Studio.

Every number here is read from committed result files (`samples/live_run/`, the v2 audit evidence
and the fault-matrix sample). If a file is missing, its tile is left out rather than guessed.
"""

from __future__ import annotations

import streamlit as st

from knotwork.arena import colour_ablation, showcase
from knotwork.studio import guide, present
from ui_chrome import switch_factory_page

ABLATION_VIEW = "Colour Ablation · v1"  # the Arena home view that shows the full result


@st.cache_resource(show_spinner=False)
def _evidence() -> tuple[colour_ablation.ColourAblation | None, showcase.Showcase | None]:
    return colour_ablation.load(), showcase.load()


def _open_evidence() -> None:
    st.session_state["arena_home_view"] = ABLATION_VIEW
    st.session_state.pop("ar_selected", None)
    switch_factory_page("model_arena")


ab, sc = _evidence()
faults = present.fault_coverage()

with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.markdown("### Knotwork · visual tasks with a proven answer key", width="content")
    st.badge("Numbers read from committed results", color="violet", icon=":material/lock:")
    st.badge("Offline", color="gray", icon=":material/cloud_off:")
st.markdown(
    "**The problem.** Vision-language models can score well on diagrams by taking shortcuts, and "
    "a benchmark whose answers come from people or models cannot tell a shortcut from real "
    "reading.  \nKnotwork draws industrial scenes and asks questions about them, and a small "
    "trusted kernel re-derives every answer from the scene itself, so each task ships with an "
    "answer key that is checked, not guessed."
)
st.markdown(
    "**Who it's for.** Teams that evaluate or post-train vision-language models and need test "
    "and training data whose labels they can trust: an arena to find where a model fails, and "
    "certified traces, preference pairs and GRPO data to train on it."
)

if ab is not None:
    lead = ab.lead()
    with st.container(border=True, key="welcome_headline"):
        st.caption(f"HEADLINE RESULT · v1 live audit · {ab.pairs} matched scenes")
        st.markdown(
            f"#### {lead.name} traced {lead.acc_unique:.0%} of cables correctly when each cable "
            f"had its own colour, and {lead.acc_mono:.0%} when they all matched."
        )
        st.markdown(
            f"Same scenes, same question, only the colours changed. {lead.acc_mono:.1%} is below "
            f"the {ab.chance_mono:.0%} a random guess gets (exact McNemar p = "
            f"{colour_ablation.format_p(lead.p_value)}): the model was following colour, not the "
            "cable. Knotwork can build that test because it knows the true answer either way."
        )

tiles = []
if sc is not None:
    gap, k = sc.widest_gap(), sc.kpis()
    tiles.append((
        "Right once vs right every time",
        f"{gap['pass_at_k']:.0%} vs {gap['pass_hat_k']:.0%}",
        f"{showcase.short(gap['model'])} on {gap['block']}, {gap['k']} tries each "
        "(Nov 27 audit, 531 calls)",
    ))  # fmt: skip
    tiles.append((
        "Best model accuracy",
        f"{k['best_acc']:.1%}",
        f"{k['best']} on certified tasks (Nov 27 audit)",
    ))  # fmt: skip
if faults.get("caught") is not None:
    tiles.append((
        "Faults caught by the kernel",
        f"{faults['caught']} / {faults['total']} classes",
        f"{faults['caught_exact']} / {faults['injected']} injected faults named exactly",
    ))  # fmt: skip
if tiles:
    for column, (label, value, note) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(label, value, note, delta_color="off", delta_arrow="off", border=True)

with st.container(horizontal=True, gap="small"):
    if st.button("Start in Studio", type="primary", icon=":material/science:",
                 key="welcome_start", help=guide.tip("welcome_start")):  # fmt: skip
        switch_factory_page("studio")
    if ab is not None and st.button("See the colour test in Arena",
                                    icon=":material/leaderboard:", key="welcome_evidence",
                                    help=guide.tip("welcome_evidence")):  # fmt: skip
        _open_evidence()
st.caption("Everything here runs offline. The five steps above go from drawing a certified scene "
           "(Studio) to comparing models (Arena), checking the kernel (Forensics), testing "
           "yourself (Human Eval) and exporting a dataset (Export).")  # fmt: skip
