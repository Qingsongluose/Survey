"""Stable name for the legacy research-tree baseline (tree0)."""

from src.agents.tree_researcher import DepthFirstTreeResearcher as Tree0Researcher
from src.research_tree import CrossLink, PaperNode, ResearchTree, TreeEdge

Tree0 = ResearchTree

__all__ = [
    "CrossLink",
    "PaperNode",
    "ResearchTree",
    "Tree0",
    "Tree0Researcher",
    "TreeEdge",
]
