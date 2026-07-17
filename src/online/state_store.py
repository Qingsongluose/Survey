"""SQLite state, metadata, idempotency, and synchronization watermarks."""

from __future__ import annotations

import json
import sqlite3
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from src.online.models import CanonicalPaper, utc_now_iso
from src.online.models import normalize_arxiv_id


@dataclass
class UpsertSummary:
    inserted: List[str]
    updated: List[str]
    unchanged: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "inserted": list(self.inserted),
            "updated": list(self.updated),
            "unchanged": list(self.unchanged),
            "inserted_count": len(self.inserted),
            "updated_count": len(self.updated),
            "unchanged_count": len(self.unchanged),
        }


class PaperStateStore:
    """Durable metadata store used independently from the vector index."""

    schema_version = "1.0"

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    work_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    categories_json TEXT NOT NULL,
                    primary_category TEXT NOT NULL,
                    doi TEXT NOT NULL,
                    arxiv_id TEXT NOT NULL,
                    arxiv_version_id TEXT NOT NULL,
                    arxiv_version INTEGER NOT NULL,
                    abs_url TEXT NOT NULL,
                    pdf_url TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    journal_ref TEXT NOT NULL,
                    raw_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_records (
                    source TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    work_id TEXT NOT NULL,
                    source_updated_at TEXT NOT NULL,
                    raw_json TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    PRIMARY KEY (source, source_id),
                    FOREIGN KEY (work_id) REFERENCES papers(work_id)
                );

                CREATE TABLE IF NOT EXISTS paper_aliases (
                    alias_id TEXT PRIMARY KEY,
                    work_id TEXT NOT NULL,
                    alias_type TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (work_id) REFERENCES papers(work_id)
                );

                CREATE TABLE IF NOT EXISTS sync_state (
                    source TEXT NOT NULL,
                    query_key TEXT NOT NULL,
                    watermark TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (source, query_key)
                );

                CREATE INDEX IF NOT EXISTS idx_papers_status
                    ON papers(status);
                CREATE INDEX IF NOT EXISTS idx_papers_updated_at
                    ON papers(updated_at);
                CREATE INDEX IF NOT EXISTS idx_source_records_work_id
                    ON source_records(work_id);
                CREATE INDEX IF NOT EXISTS idx_paper_aliases_work_id
                    ON paper_aliases(work_id);
                """
            )

    @staticmethod
    def _paper_values(paper: CanonicalPaper) -> Dict[str, object]:
        return {
            "work_id": paper.work_id,
            "source": paper.source,
            "source_id": paper.source_id,
            "title": paper.title,
            "abstract": paper.abstract,
            "authors_json": json.dumps(paper.authors, ensure_ascii=False),
            "published_at": paper.published_at,
            "updated_at": paper.updated_at,
            "categories_json": json.dumps(paper.categories, ensure_ascii=False),
            "primary_category": paper.primary_category,
            "doi": paper.doi,
            "arxiv_id": paper.arxiv_id,
            "arxiv_version_id": paper.arxiv_version_id,
            "arxiv_version": paper.arxiv_version,
            "abs_url": paper.abs_url,
            "pdf_url": paper.pdf_url,
            "comment": paper.comment,
            "journal_ref": paper.journal_ref,
            "raw_json": json.dumps(paper.raw_metadata, ensure_ascii=False),
            "content_hash": paper.content_hash,
        }

    def upsert_papers(self, papers: Iterable[CanonicalPaper]) -> UpsertSummary:
        inserted: List[str] = []
        updated: List[str] = []
        unchanged: List[str] = []
        now = utc_now_iso()
        with self.connect() as connection:
            for paper in papers:
                values = self._paper_values(paper)
                existing = connection.execute(
                    "SELECT content_hash FROM papers WHERE work_id = ?",
                    (paper.work_id,),
                ).fetchone()
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO papers (
                            work_id, source, source_id, title, abstract,
                            authors_json, published_at, updated_at, categories_json,
                            primary_category, doi, arxiv_id, arxiv_version_id,
                            arxiv_version, abs_url, pdf_url, comment, journal_ref,
                            raw_json, content_hash, status, first_seen_at, last_seen_at
                        ) VALUES (
                            :work_id, :source, :source_id, :title, :abstract,
                            :authors_json, :published_at, :updated_at, :categories_json,
                            :primary_category, :doi, :arxiv_id, :arxiv_version_id,
                            :arxiv_version, :abs_url, :pdf_url, :comment, :journal_ref,
                            :raw_json, :content_hash, 'candidate', :first_seen_at, :last_seen_at
                        )
                        """,
                        {**values, "first_seen_at": now, "last_seen_at": now},
                    )
                    inserted.append(paper.work_id)
                elif existing["content_hash"] != paper.content_hash:
                    connection.execute(
                        """
                        UPDATE papers SET
                            source=:source, source_id=:source_id, title=:title,
                            abstract=:abstract, authors_json=:authors_json,
                            published_at=:published_at, updated_at=:updated_at,
                            categories_json=:categories_json,
                            primary_category=:primary_category, doi=:doi,
                            arxiv_id=:arxiv_id, arxiv_version_id=:arxiv_version_id,
                            arxiv_version=:arxiv_version, abs_url=:abs_url,
                            pdf_url=:pdf_url, comment=:comment,
                            journal_ref=:journal_ref, raw_json=:raw_json,
                            content_hash=:content_hash, last_seen_at=:last_seen_at
                        WHERE work_id=:work_id
                        """,
                        {**values, "last_seen_at": now},
                    )
                    updated.append(paper.work_id)
                else:
                    connection.execute(
                        "UPDATE papers SET last_seen_at = ? WHERE work_id = ?",
                        (now, paper.work_id),
                    )
                    unchanged.append(paper.work_id)

                connection.execute(
                    """
                    INSERT INTO source_records (
                        source, source_id, work_id, source_updated_at,
                        raw_json, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source, source_id) DO UPDATE SET
                        work_id=excluded.work_id,
                        source_updated_at=excluded.source_updated_at,
                        raw_json=excluded.raw_json,
                        last_seen_at=excluded.last_seen_at
                    """,
                    (
                        paper.source,
                        paper.source_id,
                        paper.work_id,
                        paper.updated_at,
                        json.dumps(paper.raw_metadata, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                aliases = {
                    paper.work_id: "work_id",
                    paper.source_id: f"{paper.source}_source_id",
                }
                if paper.arxiv_id:
                    aliases[paper.arxiv_id] = "arxiv_versionless"
                    aliases[f"arxiv:{paper.arxiv_id}"] = "arxiv_work_id"
                if paper.arxiv_version_id:
                    aliases[paper.arxiv_version_id] = "arxiv_version"
                    aliases[f"arxiv:{paper.arxiv_version_id}"] = "arxiv_version"
                for alias_id, alias_type in aliases.items():
                    if not alias_id:
                        continue
                    connection.execute(
                        """
                        INSERT INTO paper_aliases (
                            alias_id, work_id, alias_type, updated_at
                        ) VALUES (?, ?, ?, ?)
                        ON CONFLICT(alias_id) DO UPDATE SET
                            work_id=excluded.work_id,
                            alias_type=excluded.alias_type,
                            updated_at=excluded.updated_at
                        """,
                        (alias_id, paper.work_id, alias_type, now),
                    )
        return UpsertSummary(inserted, updated, unchanged)

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> CanonicalPaper:
        return CanonicalPaper(
            work_id=row["work_id"],
            source=row["source"],
            source_id=row["source_id"],
            title=row["title"],
            abstract=row["abstract"],
            authors=json.loads(row["authors_json"]),
            published_at=row["published_at"],
            updated_at=row["updated_at"],
            categories=json.loads(row["categories_json"]),
            primary_category=row["primary_category"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            arxiv_version_id=row["arxiv_version_id"],
            arxiv_version=int(row["arxiv_version"]),
            abs_url=row["abs_url"],
            pdf_url=row["pdf_url"],
            comment=row["comment"],
            journal_ref=row["journal_ref"],
            raw_metadata=json.loads(row["raw_json"]),
            fetched_at=row["last_seen_at"],
        )

    def get_paper(self, work_id: str) -> Optional[CanonicalPaper]:
        resolved_id = self.resolve_alias(str(work_id)) or str(work_id)
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM papers WHERE work_id = ?", (resolved_id,)
            ).fetchone()
        return self._row_to_paper(row) if row is not None else None

    def get_papers(self, work_ids: Iterable[str]) -> List[CanonicalPaper]:
        result: List[CanonicalPaper] = []
        for work_id in work_ids:
            paper = self.get_paper(str(work_id))
            if paper is not None:
                result.append(paper)
        return result

    def set_status(self, work_ids: Iterable[str], status: str) -> None:
        ids = list(
            dict.fromkeys(
                self.resolve_alias(str(work_id)) or str(work_id)
                for work_id in work_ids
            )
        )
        if not ids:
            return
        with self.connect() as connection:
            connection.executemany(
                "UPDATE papers SET status = ? WHERE work_id = ?",
                [(str(status), work_id) for work_id in ids],
            )

    def list_by_status(self, status: str, limit: int = 1000) -> List[CanonicalPaper]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM papers WHERE status = ? ORDER BY updated_at, work_id LIMIT ?",
                (str(status), int(limit)),
            ).fetchall()
        return [self._row_to_paper(row) for row in rows]

    def resolve_alias(self, alias_id: str) -> Optional[str]:
        candidates = [str(alias_id)]
        raw = str(alias_id).strip()
        if raw.lower().startswith("arxiv:"):
            raw = raw.split(":", 1)[1]
        if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", raw, re.I) or re.fullmatch(
            r"[a-z.-]+/\d{7}(?:v\d+)?", raw, re.I
        ):
            base_id = normalize_arxiv_id(raw)[0]
            candidates.append(f"arxiv:{base_id}")
        with self.connect() as connection:
            row = None
            for candidate in dict.fromkeys(candidates):
                row = connection.execute(
                    "SELECT work_id FROM paper_aliases WHERE alias_id = ?",
                    (candidate,),
                ).fetchone()
                if row is not None:
                    break
        return str(row["work_id"]) if row is not None else None

    def aliases_for_work(self, work_id: str) -> List[str]:
        resolved_id = self.resolve_alias(str(work_id)) or str(work_id)
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT alias_id FROM paper_aliases WHERE work_id = ? ORDER BY alias_id",
                (resolved_id,),
            ).fetchall()
        return [str(row["alias_id"]) for row in rows]

    def get_sync_state(self, source: str, query_key: str) -> Optional[Dict[str, object]]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sync_state WHERE source = ? AND query_key = ?",
                (str(source), str(query_key)),
            ).fetchone()
        if row is None:
            return None
        return {
            "source": row["source"],
            "query_key": row["query_key"],
            "watermark": row["watermark"],
            "updated_at": row["updated_at"],
            "metadata": json.loads(row["metadata_json"]),
        }

    def set_sync_state(
        self,
        source: str,
        query_key: str,
        watermark: str,
        metadata: Optional[Dict[str, object]] = None,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO sync_state (
                    source, query_key, watermark, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source, query_key) DO UPDATE SET
                    watermark=excluded.watermark,
                    updated_at=excluded.updated_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    str(source),
                    str(query_key),
                    str(watermark),
                    now,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
