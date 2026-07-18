"""Typed contracts shared by the independent six-expert workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class ExpertDiagnostics:
    expert_id: str
    score_components: Dict[str, Dict[str, float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ResearchAdvice:
    expert_id: str
    frontier_scores: Dict[str, float]
    top_node_id: str
    confidence: float
    recommended_focus: str
    target_metrics: List[str]
    diagnostics: ExpertDiagnostics

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class WritingProposal:
    proposal_id: str
    expert_id: str
    action_type: str
    target_node_ids: List[str]
    destination_node_id: Optional[str] = None
    confidence: float = 0.0
    expected_metric_gain: float = 0.0
    structural_risk: float = 0.0
    rationale: str = ""
    required_evidence_packet_ids: List[str] = field(default_factory=list)
    target_metrics: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class AcceptanceCriteria:
    min_paper_count: int = 1
    required_fields: List[str] = field(default_factory=list)
    min_confidence: float = 0.0
    min_comparable_methods: Optional[int] = None
    min_shared_datasets: Optional[int] = None
    min_shared_metrics: Optional[int] = None

    @classmethod
    def from_dict(cls, payload: object) -> "AcceptanceCriteria":
        data = payload if isinstance(payload, dict) else {}
        return cls(
            min_paper_count=max(0, int(data.get("min_paper_count", 1))),
            required_fields=[
                str(item) for item in data.get("required_fields", []) if str(item)
            ],
            min_confidence=_bounded(data.get("min_confidence", 0.0)),
            min_comparable_methods=_optional_nonnegative_int(
                data.get("min_comparable_methods")
            ),
            min_shared_datasets=_optional_nonnegative_int(
                data.get("min_shared_datasets")
            ),
            min_shared_metrics=_optional_nonnegative_int(
                data.get("min_shared_metrics")
            ),
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class CrossTreeRequest:
    request_id: str
    expert_id: str
    diagnosed_writing_gap: str
    target_writing_node_id: str
    preferred_research_node_ids: List[str]
    research_query: str
    requested_evidence_type: str
    preferred_research_expert: str
    preferred_writing_expert: str
    expected_writing_action: str
    acceptance_criteria: AcceptanceCriteria
    confidence: float
    severity: float
    estimated_cost: float
    target_metrics: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class EvidencePacket:
    packet_id: str
    source_request_id: str
    source_research_node_id: str
    target_writing_node_id: str
    paper_ids: List[str]
    limitations: List[str]
    solutions: List[str]
    datasets: List[str]
    metrics: List[str]
    comparable_methods: List[str]
    supported_claims: List[str]
    residual_gaps: List[str]
    provenance: Dict[str, object]
    confidence: float
    criteria_satisfied: bool = False
    missing_requirements: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _bounded(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


def _optional_nonnegative_int(value: object) -> Optional[int]:
    if value is None or value == "":
        return None
    return max(0, int(value))
