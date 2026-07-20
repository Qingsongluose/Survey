"""Public entry point for the new R1/R2 research tree (retree2)."""

from src.six_expert.research_controller import SixExpertResearchController
from src.six_expert.research_experts import (
    EvolutionStructureExpert,
    InformationGainDriftExpert,
    R1Coefficients,
)

ReTree2Researcher = SixExpertResearchController

__all__ = [
    "EvolutionStructureExpert",
    "InformationGainDriftExpert",
    "R1Coefficients",
    "ReTree2Researcher",
    "SixExpertResearchController",
]
