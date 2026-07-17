"""Incremental arXiv Atom API client."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, List, Optional

import requests

from src.online.models import (
    CanonicalPaper,
    normalize_arxiv_id,
    normalize_whitespace,
    utc_now_iso,
)


ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"


class ArxivSource:
    """Discover recently submitted or updated arXiv papers."""

    def __init__(
        self,
        base_url: str = "https://export.arxiv.org/api/query",
        user_agent: str = "MESS-online-survey/1.0",
        timeout_seconds: float = 30.0,
        request_delay_seconds: float = 3.0,
        session=None,
    ):
        self.base_url = base_url
        self.timeout_seconds = float(timeout_seconds)
        self.request_delay_seconds = max(0.0, float(request_delay_seconds))
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    @staticmethod
    def _text(entry: ET.Element, tag: str) -> str:
        node = entry.find(tag)
        return normalize_whitespace(node.text if node is not None else "")

    @classmethod
    def parse_feed(cls, xml_text: str) -> List[CanonicalPaper]:
        root = ET.fromstring(xml_text)
        papers: List[CanonicalPaper] = []
        fetched_at = utc_now_iso()
        for entry in root.findall(f"{ATOM}entry"):
            entry_id = cls._text(entry, f"{ATOM}id")
            versionless_id, versioned_id, version = normalize_arxiv_id(entry_id)
            if not versionless_id:
                continue
            title = cls._text(entry, f"{ATOM}title")
            abstract = cls._text(entry, f"{ATOM}summary")
            authors = [
                normalize_whitespace(author.findtext(f"{ATOM}name", default=""))
                for author in entry.findall(f"{ATOM}author")
            ]
            categories = [
                normalize_whitespace(category.attrib.get("term", ""))
                for category in entry.findall(f"{ATOM}category")
            ]
            primary = entry.find(f"{ARXIV}primary_category")
            primary_category = (
                normalize_whitespace(primary.attrib.get("term", ""))
                if primary is not None
                else ""
            )
            links: Dict[str, str] = {}
            for link in entry.findall(f"{ATOM}link"):
                rel = normalize_whitespace(link.attrib.get("rel", ""))
                title_attr = normalize_whitespace(link.attrib.get("title", ""))
                href = str(link.attrib.get("href", "")).strip()
                if title_attr:
                    links[title_attr] = href
                if rel:
                    links[rel] = href
            raw_metadata = {
                "entry_id": entry_id,
                "links": links,
                "categories": categories,
            }
            papers.append(
                CanonicalPaper(
                    work_id=f"arxiv:{versionless_id}",
                    source="arxiv",
                    source_id=versioned_id,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    published_at=cls._text(entry, f"{ATOM}published"),
                    updated_at=cls._text(entry, f"{ATOM}updated"),
                    categories=categories,
                    primary_category=primary_category,
                    doi=cls._text(entry, f"{ARXIV}doi"),
                    arxiv_id=versionless_id,
                    arxiv_version_id=versioned_id,
                    arxiv_version=version,
                    abs_url=links.get("alternate", f"https://arxiv.org/abs/{versioned_id}"),
                    pdf_url=links.get("pdf", f"https://arxiv.org/pdf/{versioned_id}"),
                    comment=cls._text(entry, f"{ARXIV}comment"),
                    journal_ref=cls._text(entry, f"{ARXIV}journal_ref"),
                    raw_metadata=raw_metadata,
                    fetched_at=fetched_at,
                )
            )
        return papers

    def fetch_page(
        self,
        query: str,
        start: int,
        max_results: int,
        sort_by: str = "lastUpdatedDate",
        sort_order: str = "descending",
    ) -> List[CanonicalPaper]:
        response = self.session.get(
            self.base_url,
            params={
                "search_query": query,
                "start": int(start),
                "max_results": int(max_results),
                "sortBy": sort_by,
                "sortOrder": sort_order,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return self.parse_feed(response.text)

    def discover(
        self,
        query: str,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        page_size: int = 100,
        max_pages: int = 5,
        sort_by: str = "lastUpdatedDate",
    ) -> List[CanonicalPaper]:
        """Fetch pages until the watermark is crossed or limits are reached."""
        if since and since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        if until and until.tzinfo is None:
            until = until.replace(tzinfo=timezone.utc)
        by_work_id: Dict[str, CanonicalPaper] = {}
        for page in range(max(1, int(max_pages))):
            papers = self.fetch_page(
                query=query,
                start=page * page_size,
                max_results=page_size,
                sort_by=sort_by,
                sort_order="descending",
            )
            if not papers:
                break
            crossed_watermark = False
            for paper in papers:
                timestamp = CanonicalPaper.parse_timestamp(
                    paper.updated_at or paper.published_at
                )
                if since and timestamp and timestamp < since:
                    crossed_watermark = True
                    continue
                if until and timestamp and timestamp > until:
                    continue
                current = by_work_id.get(paper.work_id)
                if current is None or paper.arxiv_version >= current.arxiv_version:
                    by_work_id[paper.work_id] = paper
            if len(papers) < page_size or crossed_watermark:
                break
            if self.request_delay_seconds:
                time.sleep(self.request_delay_seconds)
        return sorted(
            by_work_id.values(),
            key=lambda paper: (
                paper.updated_at or paper.published_at,
                paper.work_id,
            ),
        )
