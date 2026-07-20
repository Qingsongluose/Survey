"""Stable name for the frozen EXP4 research-tree baseline (retree1)."""

from src.new_research_tree import (
    EXP4Decision,
    EXP4Policy,
    EXP4TreeResearcher,
    NewResearchTree,
)

ReTree1 = NewResearchTree
ReTree1Researcher = EXP4TreeResearcher

__all__ = [
    "EXP4Decision",
    "EXP4Policy",
    "EXP4TreeResearcher",
    "NewResearchTree",
    "ReTree1",
    "ReTree1Researcher",
]
