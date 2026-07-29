"""Pure optical-physics core: GN-model GSNR prediction.

Depends only on numpy/scipy. No database, no I/O, no configuration files --
importable and fully testable with nothing else running. That separation is
deliberate: the physics is the part that has to be right, and it should be
verifiable without standing up a warehouse.
"""

from optical.fiber import FIBERS, G652D, G654E, Fiber
from optical.link import Amplifier, ChannelResult, GridConfig, Link, Route, evaluate
from optical.modulation import FORMATS, ModulationFormat

__all__ = [
    "FIBERS",
    "FORMATS",
    "G652D",
    "G654E",
    "Amplifier",
    "ChannelResult",
    "Fiber",
    "GridConfig",
    "Link",
    "ModulationFormat",
    "Route",
    "evaluate",
]
