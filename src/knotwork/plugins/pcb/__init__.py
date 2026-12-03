"""PCB plugin: a tangle drawn as copper traces on a circuit board (untrusted; SPEC D-52)."""

from knotwork.plugins.pcb.plugin import PLUGIN, PcbPlugin, fault_effective

__all__ = ["PLUGIN", "PcbPlugin", "fault_effective"]
