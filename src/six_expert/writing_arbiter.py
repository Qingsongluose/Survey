"""Conservative local/global arbitration for wrtree1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.six_expert.contracts import CrossTreeRequest, EvidencePacket, WritingProposal


LOW_RISK_ACTIONS = {
    "REWRITE_OBJECTIVE",
    "REWRITE_DESCRIPTION",
    "ADD_TRANSITION",
    "ADD_COMPARISON",
    "ADD_COMPARISON_TABLE",
    "REWRITE_FUTURE_WORK",
    "ADD_RESIDUAL_LIMITATION",
    "KEEP",
}
MEDIUM_RISK_ACTIONS = {
    "REORDER_SECTION",
    "REORDER_SUBSECTION",
    "MOVE_SUBSECTION",
}
HIGH_RISK_ACTIONS = {"MERGE_SUBSECTIONS", "SPLIT_SUBSECTION"}


@dataclass
class ProposalEvaluation:
    proposal: WritingProposal
    raw_score: float
    normalized_score: float
    threshold: float
    evidence_sufficiency: float
    target_metric_gap: float
    agreement_experts: List[str]
    eligible: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "proposal": self.proposal.to_dict(),
            "raw_score": self.raw_score,
            "normalized_score": self.normalized_score,
            "threshold": self.threshold,
            "evidence_sufficiency": self.evidence_sufficiency,
            "target_metric_gap": self.target_metric_gap,
            "agreement_experts": self.agreement_experts,
            "eligible": self.eligible,
            "reason": self.reason,
        }


class ConservativeWritingArbiter:
    """Select at most one proposal and expose every gate in diagnostics."""

    POSITIVE_WEIGHT_SUM = 0.85

    @staticmethod
    def _risk_threshold(action: str) -> float:
        if action in HIGH_RISK_ACTIONS:
            return 0.88
        if action in MEDIUM_RISK_ACTIONS:
            return 0.82
        return 0.70

    @staticmethod
    def _agreement(
        proposal: WritingProposal, proposals: Sequence[WritingProposal]
    ) -> List[str]:
        target_set = set(proposal.target_node_ids)
        experts = {
            other.expert_id
            for other in proposals
            if other.action_type == proposal.action_type
            and set(other.target_node_ids) == target_set
        }
        return sorted(experts)

    @staticmethod
    def _evidence_sufficiency(
        proposal: WritingProposal,
        packets: Mapping[str, EvidencePacket],
    ) -> float:
        required = proposal.required_evidence_packet_ids
        if not required:
            return 1.0
        satisfied = sum(
            bool(packets.get(packet_id) and packets[packet_id].criteria_satisfied)
            for packet_id in required
        )
        return satisfied / len(required)

    @staticmethod
    def _metric_gap(
        proposal: WritingProposal, metric_gaps: Mapping[str, float]
    ) -> float:
        values = [
            max(0.0, min(1.0, float(metric_gaps[metric])))
            for metric in proposal.target_metrics
            if metric in metric_gaps
        ]
        if values:
            return sum(values) / len(values)
        return max(0.0, min(1.0, float(proposal.expected_metric_gain)))

    def evaluate(
        self,
        proposal: WritingProposal,
        proposals: Sequence[WritingProposal],
        metric_gaps: Optional[Mapping[str, float]] = None,
        packets: Optional[Mapping[str, EvidencePacket]] = None,
        global_support_experts: Optional[Iterable[str]] = None,
    ) -> ProposalEvaluation:
        metric_gap = self._metric_gap(proposal, metric_gaps or {})
        evidence = self._evidence_sufficiency(proposal, packets or {})
        risk = max(0.0, min(1.0, float(proposal.structural_risk)))
        raw = (
            0.35 * max(0.0, min(1.0, proposal.confidence))
            + 0.30 * metric_gap
            + 0.20 * evidence
            - 0.15 * risk
        )
        # The specified positive weights sum to 0.85.  Thresholding the raw
        # value at 0.88 would make high-risk actions mathematically impossible,
        # so threshold comparisons use the auditable normalized value.
        normalized = max(0.0, min(1.0, raw / self.POSITIVE_WEIGHT_SUM))
        threshold = self._risk_threshold(proposal.action_type)
        agreement = self._agreement(proposal, proposals)
        support = set(global_support_experts or [])
        eligible = normalized >= threshold and proposal.action_type != "KEEP"
        reason = "score_below_threshold"
        if proposal.action_type == "KEEP":
            reason = "keep_is_noop"
        elif eligible:
            reason = "eligible"
        if proposal.action_type in HIGH_RISK_ACTIONS:
            has_local_agreement = {"W1", "W2"}.issubset(set(agreement))
            has_global_support = bool({"G1", "G2"} & support)
            if not (has_local_agreement or has_global_support):
                eligible = False
                reason = "high_risk_requires_independent_support"
            if evidence < 1.0:
                eligible = False
                reason = "high_risk_requires_sufficient_evidence"
        return ProposalEvaluation(
            proposal=proposal,
            raw_score=raw,
            normalized_score=normalized,
            threshold=threshold,
            evidence_sufficiency=evidence,
            target_metric_gap=metric_gap,
            agreement_experts=agreement,
            eligible=eligible,
            reason=reason,
        )

    def select(
        self,
        proposals: Sequence[WritingProposal],
        metric_gaps: Optional[Mapping[str, float]] = None,
        packets: Optional[Mapping[str, EvidencePacket]] = None,
        global_support_experts: Optional[Iterable[str]] = None,
    ) -> Tuple[Optional[WritingProposal], List[ProposalEvaluation]]:
        evaluations = [
            self.evaluate(
                proposal,
                proposals,
                metric_gaps=metric_gaps,
                packets=packets,
                global_support_experts=global_support_experts,
            )
            for proposal in proposals
        ]
        eligible = [item for item in evaluations if item.eligible]
        if not eligible:
            return None, evaluations
        selected = max(
            eligible,
            key=lambda item: (
                item.normalized_score,
                item.proposal.confidence,
                -item.proposal.structural_risk,
                item.proposal.proposal_id,
            ),
        )
        return selected.proposal, evaluations


class GlobalRequestArbiter:
    """Select at most one concrete and affordable cross-tree request."""

    def __init__(self, minimum_score: float = 0.45):
        self.minimum_score = float(minimum_score)

    @staticmethod
    def score(request: CrossTreeRequest) -> float:
        return max(
            0.0,
            min(
                1.0,
                0.45 * request.confidence
                + 0.35 * request.severity
                + 0.20 * (1.0 - request.estimated_cost),
            ),
        )

    def select(
        self, requests: Sequence[Optional[CrossTreeRequest]]
    ) -> Tuple[Optional[CrossTreeRequest], List[Dict[str, object]]]:
        valid = [request for request in requests if request is not None]
        diagnostics = [
            {"request": request.to_dict(), "score": self.score(request)}
            for request in valid
        ]
        if not valid:
            return None, diagnostics
        selected = max(
            valid,
            key=lambda request: (
                self.score(request),
                request.confidence,
                request.request_id,
            ),
        )
        if self.score(selected) < self.minimum_score:
            return None, diagnostics
        return selected, diagnostics


def proposals_conflict(
    local: Optional[WritingProposal], global_proposal: Optional[WritingProposal]
) -> bool:
    if local is None or global_proposal is None:
        return False
    return bool(set(local.target_node_ids) & set(global_proposal.target_node_ids))
