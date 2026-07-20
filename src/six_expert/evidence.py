"""EvidencePacket construction and exact acceptance checks."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Sequence

from src.research_tree import ResearchTree
from src.six_expert.contracts import CrossTreeRequest, EvidencePacket
from src.six_expert.fact_store import FactStore


def _unique(values: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value).strip()))


def _residual_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", str(text or ""))
    return [
        sentence.strip()
        for sentence in sentences
        if re.search(
            r"\b(limit|remain|challenge|fail|however|boundary|trade-?off|"
            r"future work|open problem)\b",
            sentence,
            flags=re.IGNORECASE,
        )
    ][:4]


def build_evidence_packet(
    request: CrossTreeRequest,
    tree: ResearchTree,
    source_node_id: str,
    child_ids: Sequence[str],
    store: FactStore,
) -> EvidencePacket:
    """Build from the expanded parent plus newly added children.

    Including the source parent makes the causal provenance explicit and lets a
    default branch width of two satisfy a three-paper comparison request.
    """

    valid_children = [child_id for child_id in child_ids if child_id in tree.nodes]
    paper_ids = _unique([source_node_id, *valid_children])
    source = tree.nodes[source_node_id]
    edges = [
        tree.edge(source_node_id, child_id)
        for child_id in valid_children
        if tree.edge(source_node_id, child_id) is not None
    ]
    limitations = _unique(
        [
            source.limitation,
            source.limitation_evidence,
            *[edge.limitation for edge in edges],
        ]
    )
    solutions = _unique(edge.rationale for edge in edges)
    tag_maps = []
    all_datasets = []
    all_metrics = []
    for paper_id in paper_ids:
        node = tree.nodes[paper_id]
        text = FactStore.paper_text_from_node(node)
        edge = tree.edge(source_node_id, paper_id)
        if edge is not None:
            text += "\n" + edge.rationale
        tags = FactStore.extract_tags(text)
        tag_maps.append(tags)
        all_datasets.extend(tags["datasets"])
        all_metrics.extend(tags["metrics"])
    shared_datasets = FactStore.shared_tags(tag_maps, "datasets")
    shared_metrics = FactStore.shared_tags(tag_maps, "metrics")
    comparable_methods = _unique(tree.nodes[paper_id].title for paper_id in paper_ids)
    supported_claims = _unique(
        f"{tree.nodes[child_id].title} responds to {source.title}: {edge.rationale}"
        for child_id, edge in (
            (child_id, tree.edge(source_node_id, child_id))
            for child_id in valid_children
        )
        if edge is not None and edge.rationale
    )
    residual_gaps = _unique(
        residual
        for paper_id in paper_ids
        for residual in _residual_sentences(
            f"{tree.nodes[paper_id].abstract} {tree.nodes[paper_id].limitation}"
        )
    )
    edge_confidences = [
        max(
            0.0,
            min(
                1.0,
                0.55 * float(edge.relation_score)
                + 0.30 * float(edge.retrieval_score)
                + 0.15 * float(bool(edge.verified)),
            ),
        )
        for edge in edges
    ]
    confidence = (
        sum(edge_confidences) / len(edge_confidences)
        if edge_confidences
        else 0.0
    )
    provenance = {
        "source_parent_id": source_node_id,
        "new_child_ids": list(valid_children),
        "papers": {
            paper_id: {
                "title": tree.nodes[paper_id].title,
                "date": tree.nodes[paper_id].date,
                "parent_id": tree.nodes[paper_id].parent_id,
            }
            for paper_id in paper_ids
        },
        "edges": [
            {
                "parent_id": edge.parent_id,
                "child_id": edge.child_id,
                "limitation": edge.limitation,
                "rationale": edge.rationale,
                "relation_score": edge.relation_score,
                "retrieval_score": edge.retrieval_score,
                "verified": edge.verified,
                "temporal_status": edge.temporal_status,
            }
            for edge in edges
        ],
        "shared_datasets": shared_datasets,
        "shared_metrics": shared_metrics,
    }
    packet = EvidencePacket(
        packet_id=f"packet_{request.request_id}",
        source_request_id=request.request_id,
        source_research_node_id=source_node_id,
        target_writing_node_id=request.target_writing_node_id,
        paper_ids=paper_ids,
        limitations=limitations,
        solutions=solutions,
        datasets=sorted(set(all_datasets)),
        metrics=sorted(set(all_metrics)),
        comparable_methods=comparable_methods,
        supported_claims=supported_claims,
        residual_gaps=residual_gaps,
        provenance=provenance,
        confidence=confidence,
    )
    evaluate_evidence_packet(packet, request)
    return packet


def evaluate_evidence_packet(
    packet: EvidencePacket, request: CrossTreeRequest
) -> EvidencePacket:
    criteria = request.acceptance_criteria
    missing: List[str] = []
    if len(packet.paper_ids) < criteria.min_paper_count:
        missing.append(
            f"paper_count<{criteria.min_paper_count} ({len(packet.paper_ids)})"
        )
    fields = packet.to_dict()
    for field_name in criteria.required_fields:
        if field_name not in fields or not fields[field_name]:
            missing.append(f"required_field:{field_name}")
    if packet.confidence < criteria.min_confidence:
        missing.append(
            f"confidence<{criteria.min_confidence:.3f} ({packet.confidence:.3f})"
        )
    if (
        criteria.min_comparable_methods is not None
        and len(packet.comparable_methods) < criteria.min_comparable_methods
    ):
        missing.append(
            "comparable_methods"
            f"<{criteria.min_comparable_methods} ({len(packet.comparable_methods)})"
        )
    shared_datasets = list(packet.provenance.get("shared_datasets", []))
    if (
        criteria.min_shared_datasets is not None
        and len(shared_datasets) < criteria.min_shared_datasets
    ):
        missing.append(
            "shared_datasets"
            f"<{criteria.min_shared_datasets} ({len(shared_datasets)})"
        )
    shared_metrics = list(packet.provenance.get("shared_metrics", []))
    if (
        criteria.min_shared_metrics is not None
        and len(shared_metrics) < criteria.min_shared_metrics
    ):
        missing.append(
            f"shared_metrics<{criteria.min_shared_metrics} ({len(shared_metrics)})"
        )
    packet.missing_requirements = missing
    packet.criteria_satisfied = not missing
    return packet


def request_to_writing_proposal(
    request: CrossTreeRequest, packet: EvidencePacket
) -> WritingProposal:
    from src.six_expert.contracts import WritingProposal

    return WritingProposal(
        proposal_id=f"global_action_{request.request_id}",
        expert_id=request.preferred_writing_expert,
        action_type=request.expected_writing_action,
        target_node_ids=[request.target_writing_node_id],
        confidence=min(request.confidence, packet.confidence),
        expected_metric_gain=request.severity,
        structural_risk=0.10,
        rationale=(
            f"{request.diagnosed_writing_gap} Use grounded EvidencePacket "
            f"{packet.packet_id}; preserve unsupported residual uncertainty."
        ),
        required_evidence_packet_ids=[packet.packet_id],
        target_metrics=list(request.target_metrics),
    )
