"""Cold-start corridor empirical shrinkage prior updates and gradient clipping."""

from .contracts import (
    CorridorPriorState,
    PriorStepOutcome,
    PriorUpdateConfig,
    RankedSlotScore,
)
from .service import ColdStartPriorStepper

__all__ = [
    "ColdStartPriorStepper",
    "CorridorPriorState",
    "PriorStepOutcome",
    "PriorUpdateConfig",
    "RankedSlotScore",
]
