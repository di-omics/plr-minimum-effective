"""plr-minimum-effective: discover the maximum unique-reads-per-dollar recipe.

An agent learns a minimal effective reaction under a run budget, warm-started by
what you teach it, with CV-flagged mechanical faults excluded so the search stays
honest. Plant-and-recover; pure Python; no hardware.
"""

from .surface import LibrarySurface, KNOBS, to_real, to_norm, cost
from .agent import URPDAgent
from .prior import TeachablePrior, default_expert_prior
from .loop import DiscoveryConfig, DiscoveryLoop, compare
from .droplet import DropletBridge, Platform, PLATE, DROPLET

__all__ = [
    "LibrarySurface", "KNOBS", "to_real", "to_norm", "cost",
    "URPDAgent", "TeachablePrior", "default_expert_prior",
    "DiscoveryConfig", "DiscoveryLoop", "compare",
    "DropletBridge", "Platform", "PLATE", "DROPLET", "structural", "realized_value",
    "VisionQC", "CHECKPOINTS", "where_cv_sees", "recall_sweep",
]

_LAZY = {
    "structural": "bridge", "realized_value": "bridge",
    "VisionQC": "vision", "CHECKPOINTS": "vision",
    "where_cv_sees": "vision", "recall_sweep": "vision",
}


def __getattr__(name):
    # Load bridge and vision on first use, so `python -m min_effective.bridge`
    # and `python -m min_effective.vision` run without a runpy warning.
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module("." + _LAZY[name], __name__), name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
