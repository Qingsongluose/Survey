"""Delta FAISS index and a base-plus-delta MESS database facade."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.online.models import CanonicalPaper
from src.online.models import normalize_arxiv_id
from src.online.state_store import PaperStateStore


RankedResult = Tuple[str, float]


def merge_ranked_results(
    base_results: Sequence[RankedResult],
    delta_results: Sequence[RankedResult],
    limit: int,
    rrf_k: int = 60,
) -> List[RankedResult]:
    """Merge incomparable index scores using reciprocal-rank fusion."""
    scores: Dict[str, float] = {}
    best_rank: Dict[str, int] = {}
    for result_list in (base_results, delta_results):
        for rank, (paper_id, _) in enumerate(result_list, start=1):
            paper_id = str(paper_id)
            scores[paper_id] = scores.get(paper_id, 0.0) + 1.0 / (rrf_k + rank)
            best_rank[paper_id] = min(best_rank.get(paper_id, rank), rank)
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )
    return ranked[: max(0, int(limit))]


class DeltaFaissIndex:
    """Small append/update index for papers discovered after the base snapshot."""

    schema_version = "1.0"

    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        encoder,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder
        self._faiss = None
        self._index = None
        self._metadata = self._load_metadata()

    def _load_faiss(self):
        if self._faiss is None:
            try:
                import faiss
            except ImportError as exc:
                raise RuntimeError(
                    "Delta FAISS requires faiss-cpu. Install the project requirements "
                    "inside the MESS environment before running online ingestion."
                ) from exc
            self._faiss = faiss
        return self._faiss

    def _load_metadata(self) -> Dict[str, object]:
        if not self.metadata_path.exists():
            return {
                "schema_version": self.schema_version,
                "dimension": 0,
                "next_vector_id": 1,
                "paper_to_vector_id": {},
                "content_hashes": {},
            }
        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        payload.setdefault("dimension", 0)
        payload.setdefault("next_vector_id", 1)
        payload.setdefault("paper_to_vector_id", {})
        payload.setdefault("content_hashes", {})
        return payload

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        encoded = self.encoder.encode(list(texts), show_progress_bar=False)
        vectors = np.asarray(encoded, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return self._normalize(vectors)

    def _load_or_create_index(self, dimension: int):
        faiss = self._load_faiss()
        if self._index is not None:
            if int(self._index.d) != int(dimension):
                raise ValueError(
                    f"Delta FAISS dimension mismatch: {self._index.d} != {dimension}"
                )
            return self._index
        if self.index_path.exists():
            self._index = faiss.read_index(str(self.index_path))
            if int(self._index.d) != int(dimension):
                raise ValueError(
                    f"Delta FAISS dimension mismatch: {self._index.d} != {dimension}"
                )
        else:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(int(dimension)))
        return self._index

    def _atomic_write_metadata(self) -> None:
        temporary = self.metadata_path.with_suffix(self.metadata_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.metadata_path)

    def _persist(self) -> None:
        if self._index is None:
            return
        faiss = self._load_faiss()
        temporary = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        faiss.write_index(self._index, str(temporary))
        os.replace(temporary, self.index_path)
        self._atomic_write_metadata()

    def upsert(self, papers: Iterable[CanonicalPaper]) -> Dict[str, object]:
        paper_list = list(papers)
        content_hashes = self._metadata["content_hashes"]
        changed = [
            paper
            for paper in paper_list
            if content_hashes.get(paper.work_id) != paper.content_hash
        ]
        changed_ids = {paper.work_id for paper in changed}
        skipped = [
            paper.work_id for paper in paper_list if paper.work_id not in changed_ids
        ]
        if not changed:
            return {
                "upserted_ids": [],
                "skipped_ids": skipped,
                "upserted_count": 0,
                "skipped_count": len(skipped),
            }

        vectors = self._encode(
            [f"search_document: {paper.document_text}" for paper in changed]
        )
        index = self._load_or_create_index(vectors.shape[1])
        self._metadata["dimension"] = int(vectors.shape[1])
        mapping = self._metadata["paper_to_vector_id"]
        vector_ids: List[int] = []
        for paper in changed:
            existing_id = mapping.get(paper.work_id)
            if existing_id is None:
                existing_id = int(self._metadata["next_vector_id"])
                self._metadata["next_vector_id"] = existing_id + 1
                mapping[paper.work_id] = existing_id
            else:
                index.remove_ids(np.asarray([int(existing_id)], dtype="int64"))
            vector_ids.append(int(existing_id))
            content_hashes[paper.work_id] = paper.content_hash
        index.add_with_ids(vectors, np.asarray(vector_ids, dtype="int64"))
        self._persist()
        return {
            "upserted_ids": [paper.work_id for paper in changed],
            "skipped_ids": skipped,
            "upserted_count": len(changed),
            "skipped_count": len(skipped),
        }

    def search(self, query: str, limit: int) -> List[RankedResult]:
        if not self.index_path.exists() and self._index is None:
            return []
        dimension = int(self._metadata.get("dimension", 0))
        if dimension <= 0:
            return []
        index = self._load_or_create_index(dimension)
        if int(index.ntotal) <= 0:
            return []
        query_vector = self._encode([f"search_query: {query}"])
        scores, vector_ids = index.search(
            query_vector,
            min(max(1, int(limit)), int(index.ntotal)),
        )
        reverse = {
            int(vector_id): paper_id
            for paper_id, vector_id in self._metadata["paper_to_vector_id"].items()
        }
        return [
            (reverse[int(vector_id)], float(scores[0][rank]))
            for rank, vector_id in enumerate(vector_ids[0])
            if int(vector_id) >= 0 and int(vector_id) in reverse
        ]


class IncrementalDatabase:
    """Expose base and online papers through the interface used by MESS."""

    def __init__(
        self,
        base_database,
        state_store: PaperStateStore,
        delta_index: Optional[DeltaFaissIndex] = None,
    ):
        self.base = base_database
        self.state_store = state_store
        self.delta_index = delta_index
        self.embedding_model = base_database.embedding_model

    def _base_record(self, paper_id: str) -> Optional[Dict[str, object]]:
        paper_index = getattr(self.base, "paper_index", {})
        record = paper_index.get(paper_id)
        return dict(record) if isinstance(record, dict) else None

    def _record(self, paper_id: str) -> Optional[Dict[str, object]]:
        online_paper = self.state_store.get_paper(paper_id)
        if online_paper is not None:
            return online_paper.as_mess_record()
        record = self._base_record(paper_id)
        if record is not None:
            return record
        return None

    @staticmethod
    def _arxiv_base(value: str) -> str:
        text = str(value or "").strip()
        if text.lower().startswith("arxiv:"):
            text = text.split(":", 1)[1]
        modern = re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", text, re.I)
        legacy = re.fullmatch(r"[a-z.-]+/\d{7}(?:v\d+)?", text, re.I)
        if not modern and not legacy:
            return ""
        return normalize_arxiv_id(text)[0]

    def base_alias_for_paper(self, paper: CanonicalPaper) -> Optional[str]:
        paper_index = getattr(self.base, "paper_index", {})
        exact_candidates = [
            paper.source_id,
            paper.arxiv_version_id,
            paper.arxiv_id,
            paper.work_id,
        ]
        for candidate in exact_candidates:
            if candidate and candidate in paper_index:
                return str(candidate)
        if not paper.arxiv_id:
            return None
        for base_id in paper_index:
            if self._arxiv_base(str(base_id)) == paper.arxiv_id:
                return str(base_id)
        return None

    def preferred_paper_id(
        self,
        paper: CanonicalPaper,
        existing_tree_ids: Optional[Sequence[str]] = None,
    ) -> str:
        if paper.arxiv_id:
            for tree_id in existing_tree_ids or []:
                if self._arxiv_base(str(tree_id)) == paper.arxiv_id:
                    return str(tree_id)
        return self.base_alias_for_paper(paper) or paper.work_id

    def base_contains_exact_version(self, paper: CanonicalPaper) -> bool:
        paper_index = getattr(self.base, "paper_index", {})
        return any(
            candidate and candidate in paper_index
            for candidate in (paper.source_id, paper.arxiv_version_id)
        )

    def get_paper_info_from_ids(self, ids: Iterable[str]) -> List[Dict[str, object]]:
        records = []
        for paper_id in ids:
            record = self._record(str(paper_id))
            if record is not None:
                records.append(record)
        return records

    def get_title_from_ids(self, ids: Iterable[str]) -> List[str]:
        return [
            str((self._record(str(paper_id)) or {}).get("title", "Unknown"))
            for paper_id in ids
        ]

    def get_titles_from_citations(self, citations: Sequence[str]) -> List[str]:
        """Resolve citation strings using the frozen MESS title index.

        The writer's reference post-processing uses this legacy MESS method.
        Keep the same ranking behavior for the base corpus and fall back to a
        Delta result when a citation only matches a newly ingested paper.
        """
        citations = [str(citation) for citation in citations]
        base_ids = []
        if hasattr(self.base, "get_titles_from_citations"):
            base_ids = list(self.base.get_titles_from_citations(citations))
        results = []
        for index, citation in enumerate(citations):
            base_id = (
                str(base_ids[index])
                if index < len(base_ids) and base_ids[index]
                else "Unknown"
            )
            if base_id not in {"", "Unknown"}:
                results.append(
                    self.state_store.resolve_alias(base_id) or base_id
                )
                continue
            delta_results = (
                self.delta_index.search(citation, 1)
                if self.delta_index is not None
                else []
            )
            if delta_results:
                delta_id = str(delta_results[0][0])
                results.append(
                    self.state_store.resolve_alias(delta_id) or delta_id
                )
            else:
                results.append("Unknown")
        return results

    def get_abs_from_ids(self, ids: Iterable[str]) -> List[str]:
        return [
            str((self._record(str(paper_id)) or {}).get("abs", ""))
            for paper_id in ids
        ]

    def get_date_from_ids(self, ids: Iterable[str]) -> List[str]:
        dates = []
        for paper_id in ids:
            record = self._record(str(paper_id)) or {}
            date = (
                record.get("date")
                or record.get("published_at")
                or record.get("updated_at")
                or ""
            )
            dates.append(str(date))
        return dates

    def get_ids_with_scores_from_query(
        self, query: str, num: int, shuffle: bool = False
    ) -> List[RankedResult]:
        base_results = self.base.get_ids_with_scores_from_query(
            query, num=num, shuffle=shuffle
        )
        delta_results = (
            self.delta_index.search(query, num) if self.delta_index is not None else []
        )
        canonical_base = [
            (self.state_store.resolve_alias(paper_id) or paper_id, score)
            for paper_id, score in base_results
        ]
        canonical_delta = [
            (self.state_store.resolve_alias(paper_id) or paper_id, score)
            for paper_id, score in delta_results
        ]
        return merge_ranked_results(canonical_base, canonical_delta, num)

    def get_ids_from_query(self, query: str, num: int, shuffle: bool = False) -> List[str]:
        return [
            paper_id
            for paper_id, _ in self.get_ids_with_scores_from_query(
                query, num=num, shuffle=shuffle
            )
        ]

    def rank_texts_by_query(
        self, query: str, texts: Sequence[str], num: Optional[int] = None
    ):
        return self.base.rank_texts_by_query(query, texts, num=num)

    def rank_ids_by_query(
        self, query: str, candidate_ids: Sequence[str], num: Optional[int] = None
    ) -> List[str]:
        ids = [
            str(paper_id)
            for paper_id in dict.fromkeys(candidate_ids)
            if self._record(str(paper_id)) is not None
        ]
        texts = []
        for paper_id in ids:
            record = self._record(paper_id) or {}
            texts.append(f"{record.get('title', '')}\n{record.get('abs', '')}")
        ranked = self.rank_texts_by_query(query, texts, num=num)
        return [ids[int(index)] for index, _ in ranked if 0 <= int(index) < len(ids)]
