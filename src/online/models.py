"""Canonical records shared by online scholarly-data sources."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


_ARXIV_VERSION_RE = re.compile(r"(?P<base>.+?)(?:v(?P<version>\d+))?$", re.I)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_whitespace(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_arxiv_id(value: object) -> tuple[str, str, int]:
    """Return versionless id, versioned id, and numeric version."""
    text = str(value or "").strip()
    text = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "", text, flags=re.I)
    text = re.sub(r"\.pdf$", "", text, flags=re.I)
    match = _ARXIV_VERSION_RE.fullmatch(text)
    if not match:
        return text, text, 0
    base = match.group("base")
    version = int(match.group("version") or 0)
    return base, text, version


@dataclass
class CanonicalPaper:
    """One normalized scholarly work with source-specific provenance."""

    work_id: str
    source: str
    source_id: str
    title: str
    abstract: str = ""
    authors: List[str] = field(default_factory=list)
    published_at: str = ""
    updated_at: str = ""
    categories: List[str] = field(default_factory=list)
    primary_category: str = ""
    doi: str = ""
    arxiv_id: str = ""
    arxiv_version_id: str = ""
    arxiv_version: int = 0
    abs_url: str = ""
    pdf_url: str = ""
    comment: str = ""
    journal_ref: str = ""
    raw_metadata: Dict[str, object] = field(default_factory=dict)
    fetched_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.work_id = str(self.work_id).strip()
        self.source = str(self.source).strip().lower()
        self.source_id = str(self.source_id).strip()
        self.title = normalize_whitespace(self.title)
        self.abstract = normalize_whitespace(self.abstract)
        self.authors = [
            normalize_whitespace(author) for author in self.authors if normalize_whitespace(author)
        ]
        self.categories = list(
            dict.fromkeys(
                normalize_whitespace(category)
                for category in self.categories
                if normalize_whitespace(category)
            )
        )
        self.doi = str(self.doi or "").strip().lower()

    @property
    def effective_date(self) -> str:
        return self.published_at or self.updated_at

    @property
    def document_text(self) -> str:
        return f"{self.title}\n{self.abstract}".strip()

    @property
    def content_hash(self) -> str:
        payload = {
            "work_id": self.work_id,
            "source": self.source,
            "source_id": self.source_id,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "published_at": self.published_at,
            "updated_at": self.updated_at,
            "categories": self.categories,
            "primary_category": self.primary_category,
            "doi": self.doi,
            "arxiv_version_id": self.arxiv_version_id,
            "arxiv_version": self.arxiv_version,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["content_hash"] = self.content_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "CanonicalPaper":
        allowed = {
            field_name
            for field_name in cls.__dataclass_fields__
        }
        return cls(**{key: value for key, value in payload.items() if key in allowed})

    def as_mess_record(self) -> Dict[str, object]:
        """Return the field names expected by the existing MESS database wrapper."""
        return {
            "id": self.work_id,
            "title": self.title,
            "abs": self.abstract,
            "date": self.effective_date,
            "authors": list(self.authors),
            "categories": list(self.categories),
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "source": self.source,
            "source_id": self.source_id,
        }

    @staticmethod
    def parse_timestamp(value: str) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
