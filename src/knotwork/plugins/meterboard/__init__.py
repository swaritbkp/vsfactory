"""Meter-board plugin: feeders -> tangle -> mixed dials, LCDs and LED bars (untrusted; SPEC D-52)."""

from knotwork.plugins.meterboard.plugin import PLUGIN, MeterboardPlugin, fault_effective

__all__ = ["PLUGIN", "MeterboardPlugin", "fault_effective"]
