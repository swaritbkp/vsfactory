"""Run-seeded answer balancing (SPEC D-34, D-51): where a run's balanced answers start.

D-34 cycles a family's answers by the slot's ordinal among same-family slots, so every block of
consecutive same-family items covers each answer exactly once. On its own that makes the *first*
item of a family always take the first answer (a one-item run of P2 was always "green", of T2
always 0 crossings). Shifting every ordinal by a run-seeded offset keeps each block exact and makes
the starting answer depend on the run's root seed instead.
"""

from __future__ import annotations

from typing import Any

from knotwork.knotcore.seeds import SeedTree

#: lcm(1..10): the offset is uniform modulo every cycle length the plugins use (2..10)
OFFSET_SPAN = 2520


def run_ordinal(profile: dict[str, Any]) -> int | None:
    """The slot ordinal (``_ordinal``) shifted by an offset drawn from the run's balance seed and
    the family; the raw ordinal when no seed is given, None when no ordinal is given."""
    o = profile.get("_ordinal")
    if o is None:
        return None
    seed = profile.get("_balance_seed")
    if seed is None:
        return int(o)
    family = str(profile.get("_family") or "")
    return int(o) + int(
        SeedTree(int(seed)).child("ordinal_offset", family).rng().integers(OFFSET_SPAN)
    )
