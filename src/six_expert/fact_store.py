"""Read-only factual feature store shared by all six experts."""

from __future__ import annotations

import math
import re
from collections import Counter
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

from src.article_structure_tree import ArticleStructureTree
from src.research_tree import ResearchTree


DATASET_PATTERN = re.compile(
    r"\b(?:ImageNet(?:-\d+[Kk]?)?|CIFAR-?10|CIFAR-?100|COCO|"
    r"SQuAD(?:2\.0)?|GLUE|SuperGLUE|WikiText(?:-\d+)?|MMLU|"
    r"HumanEval|GSM8K|Cityscapes|KITTI|LibriSpeech|"
    r"[A-Z][A-Za-z0-9_-]{1,24}(?:Dataset|Bench|Corpus)|"
    r"[A-Z][A-Za-z]{1,16}[-_]\d{1,4}[Kk]?)\b"
)
METRIC_PATTERN = re.compile(
    r"\b(accuracy|precision|recall|f1|auc|auroc|map|ndcg|bleu|rouge|"
    r"perplexity|latency|throughput|memory|flops|wer|cer|miou|fid|"
    r"success rate|error rate)\b",
    flags=re.IGNORECASE,
)
METHOD_PATTERN = re.compile(
    r"\b(transformer|cnn|rnn|gnn|diffusion|retrieval|contrastive|"
    r"reinforcement|bayesian|graph-based|prompting|fine-tuning|"
    r"adapter|mixture-of-experts|multi-agent)\b",
    flags=re.IGNORECASE,
)


class FactStore:
    """Facts are snapshotted at construction; experts receive no mutation API."""

    def __init__(
        self,
        research_tree: ResearchTree,
        article_tree: Optional[ArticleStructureTree] = None,
        db=None,
        evidence_packets: Optional[Mapping[str, object]] = None,
    ):
        self._db = db
        self._paper_texts = {
            paper_id: self.paper_text_from_node(node)
            for paper_id, node in research_tree.nodes.items()
        }
        self._paper_tags = {
            paper_id: MappingProxyType(
                {
                    key: frozenset(values)
                    for key, values in self.extract_tags(text).items()
                }
            )
            for paper_id, text in self._paper_texts.items()
        }
        self._research_snapshot = self._freeze(research_tree.to_dict())
        self._article_snapshot = self._freeze(
            article_tree.to_dict() if article_tree is not None else {}
        )
        self._evidence_packets = self._freeze(
            {
                key: (
                    value.to_dict() if hasattr(value, "to_dict") else value
                )
                for key, value in (evidence_packets or {}).items()
            }
        )

    @classmethod
    def _freeze(cls, value):
        if isinstance(value, dict):
            return MappingProxyType(
                {key: cls._freeze(item) for key, item in value.items()}
            )
        if isinstance(value, list):
            return tuple(cls._freeze(item) for item in value)
        if isinstance(value, set):
            return frozenset(cls._freeze(item) for item in value)
        return value

    @staticmethod
    def paper_text_from_node(node) -> str:
        return "\n".join(
            part
            for part in [
                str(getattr(node, "title", "")),
                str(getattr(node, "abstract", "")),
                str(getattr(node, "limitation", "")),
            ]
            if part
        )

    @property
    def paper_texts(self) -> Mapping[str, str]:
        return MappingProxyType(self._paper_texts)

    @property
    def paper_tags(self) -> Mapping[str, Mapping[str, Set[str]]]:
        return MappingProxyType(self._paper_tags)

    @property
    def research_snapshot(self) -> Mapping[str, object]:
        return self._research_snapshot

    @property
    def article_snapshot(self) -> Mapping[str, object]:
        return self._article_snapshot

    @property
    def evidence_packets(self) -> Mapping[str, object]:
        return self._evidence_packets

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return set(re.findall(r"[a-z0-9]+", str(text).lower()))

    @classmethod
    def lexical_similarity(cls, left: str, right: str) -> float:
        left_tokens = cls._tokens(left)
        right_tokens = cls._tokens(right)
        union = left_tokens | right_tokens
        return len(left_tokens & right_tokens) / len(union) if union else 0.0

    def similarities(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        if self._db is not None and hasattr(self._db, "rank_texts_by_query"):
            try:
                ranked = self._db.rank_texts_by_query(
                    str(query), list(texts), num=len(texts)
                )
                by_index = {int(index): float(score) for index, score in ranked}
                return [
                    self._cosine_to_unit(by_index.get(index, 0.0))
                    for index in range(len(texts))
                ]
            except Exception:
                pass
        return [self.lexical_similarity(query, text) for text in texts]

    def similarity(self, query: str, text: str) -> float:
        return self.similarities(query, [text])[0]

    @staticmethod
    def _cosine_to_unit(value: float) -> float:
        if not math.isfinite(value):
            return 0.0
        return max(0.0, min(1.0, (float(value) + 1.0) / 2.0))

    def max_similarity(self, query: str, texts: Iterable[str]) -> float:
        values = self.similarities(query, list(texts))
        return max(values, default=0.0)

    @staticmethod
    def extract_tags(text: str) -> Dict[str, Set[str]]:
        raw = str(text or "")
        datasets = {
            match.group(0).strip()
            for match in DATASET_PATTERN.finditer(raw)
            if any(char.isupper() or char.isdigit() for char in match.group(0))
        }
        metrics = {match.group(0).lower() for match in METRIC_PATTERN.finditer(raw)}
        methods = {match.group(0).lower() for match in METHOD_PATTERN.finditer(raw)}
        constraints = {
            token
            for token in (
                "low-resource",
                "few-shot",
                "zero-shot",
                "real-time",
                "robustness",
                "distribution shift",
                "privacy",
                "fairness",
                "energy",
                "memory",
            )
            if token in raw.lower()
        }
        return {
            "datasets": datasets,
            "metrics": metrics,
            "methods": methods,
            "constraints": constraints,
        }

    @staticmethod
    def shared_tags(
        tag_maps: Sequence[Mapping[str, Set[str]]], key: str
    ) -> List[str]:
        counts = Counter(
            value for mapping in tag_maps for value in mapping.get(key, set())
        )
        return sorted(value for value, count in counts.items() if count >= 2)
