"""Run one scheduled arXiv -> Delta FAISS -> ResearchTree/article update."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import database
from src.model import APIModel
from src.online.arxiv_source import ArxivSource
from src.online.article_tree_updater import OnlineArticleTreeUpdater
from src.online.incremental_index import DeltaFaissIndex, IncrementalDatabase
from src.online.pipeline import OnlineUpdatePipeline, SemanticCandidateFilter
from src.online.research_tree_updater import LLMRelationJudge, OnlineResearchTreeUpdater
from src.online.state_store import PaperStateStore
from src.provider_config import (
    resolve_image_provider,
    resolve_provider,
    resolve_vision_provider,
)
from src.agents.illustrator import IllustratorAgent
from src.article_structure_tree import ArticleStructureTree
from src.research_tree import ResearchTree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Incrementally discover arXiv papers and maintain ResearchTree "
            "and (optionally) ArticleStructureTree"
        )
    )
    parser.add_argument("--config", required=True, help="Online update JSON config")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--since", default="", help="Optional ISO-8601 lower watermark")
    return parser.parse_args()


def _load_config(path: Path) -> Dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Online config must be a JSON object")
    return payload


def _path(config_dir: Path, value: object) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def _required(config: Dict[str, object], key: str) -> str:
    value = str(config.get(key, "")).strip()
    if not value:
        raise ValueError(f"Missing required online config field: {key}")
    return value


def _load_tree(active_path: Path, seed_path: Path) -> ResearchTree:
    selected = active_path if active_path.exists() else seed_path
    if not selected.exists():
        raise FileNotFoundError(
            f"No active or seed ResearchTree found: {active_path}, {seed_path}"
        )
    payload = json.loads(selected.read_text(encoding="utf-8"))
    tree = ResearchTree.from_dict(payload)
    errors = tree.validate()
    if errors:
        raise ValueError(f"Invalid seed ResearchTree: {errors}")
    return tree


def _load_article_tree(
    active_path: Path, seed_path: Path
) -> ArticleStructureTree:
    selected = active_path if active_path.exists() else seed_path
    if not selected.exists():
        raise FileNotFoundError(
            f"No active or seed ArticleStructureTree found: {active_path}, {seed_path}"
        )
    payload = json.loads(selected.read_text(encoding="utf-8"))
    tree = ArticleStructureTree.from_dict(payload)
    errors = tree.validate()
    if errors:
        raise ValueError(f"Invalid seed ArticleStructureTree: {errors}")
    return tree


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = _load_config(config_path)
    config_dir = config_path.parent

    topic = _required(config, "topic")
    arxiv_query = _required(config, "arxiv_query")
    db_path = _path(config_dir, _required(config, "db_path"))
    state_db_path = _path(config_dir, _required(config, "state_db"))
    delta_index_path = _path(config_dir, _required(config, "delta_index"))
    delta_metadata_path = _path(config_dir, _required(config, "delta_metadata"))
    seed_tree_path = _path(config_dir, _required(config, "seed_research_tree_path"))
    active_tree_path = _path(
        config_dir, _required(config, "active_research_tree_path")
    )
    output_dir = _path(config_dir, _required(config, "output_dir"))
    output_dir.mkdir(parents=True, exist_ok=True)
    article_update_enabled = bool(config.get("enable_article_update", False))
    article_seed_path = None
    article_active_path = None
    article_output_dir = None
    if article_update_enabled:
        article_seed_path = _path(
            config_dir, _required(config, "seed_article_tree_path")
        )
        article_active_path = _path(
            config_dir, _required(config, "active_article_tree_path")
        )
        article_output_dir = _path(
            config_dir, _required(config, "article_output_dir")
        )
        article_output_dir.mkdir(parents=True, exist_ok=True)

    base_db = database(
        str(db_path),
        str(config.get("embedding_model", "nomic-ai/nomic-embed-text-v1")),
    )
    state_store = PaperStateStore(str(state_db_path))
    delta_index = DeltaFaissIndex(
        str(delta_index_path),
        str(delta_metadata_path),
        base_db.embedding_model,
    )
    online_db = IncrementalDatabase(base_db, state_store, delta_index)

    source = ArxivSource(
        base_url=str(
            config.get("arxiv_api_url", "https://export.arxiv.org/api/query")
        ),
        user_agent=str(config.get("user_agent", "MESS-online-survey/1.0")),
        timeout_seconds=float(config.get("request_timeout_seconds", 30)),
        request_delay_seconds=float(config.get("request_delay_seconds", 3)),
    )
    relation_mode = str(config.get("relation_mode", "supporting")).strip().lower()
    relation_judge = None
    allow_unverified_primary = relation_mode == "embedding"
    if relation_mode == "llm":
        provider_config = _path(
            config_dir,
            config.get("provider_config", "../configs/providers.local.json"),
        )
        provider = resolve_provider(
            provider=str(config.get("provider", "")),
            config_path=str(provider_config),
        )
        relation_judge = LLMRelationJudge(
            APIModel(provider.model, provider.api_key, provider.api_url)
        )
    elif relation_mode not in {"supporting", "embedding"}:
        raise ValueError(
            "relation_mode must be one of: supporting, embedding, llm"
        )

    tree = _load_tree(active_tree_path, seed_tree_path)
    updater = OnlineResearchTreeUpdater(
        online_db,
        relation_judge=relation_judge,
        parent_similarity_threshold=float(
            config.get("parent_similarity_threshold", 0.55)
        ),
        parent_match_margin=float(config.get("parent_match_margin", 0.02)),
        min_relation_score=float(config.get("min_relation_score", 0.55)),
        parent_candidate_limit=int(config.get("parent_candidate_limit", 5)),
        allow_unverified_primary=allow_unverified_primary,
        allow_unknown_dates=bool(config.get("allow_unknown_dates", True)),
    )
    pipeline = OnlineUpdatePipeline(
        source=source,
        state_store=state_store,
        delta_index=delta_index,
        candidate_filter=SemanticCandidateFilter(
            online_db,
            minimum_score=float(config.get("minimum_relevance_score", 0.45)),
        ),
        tree_updater=updater,
        online_database=online_db,
    )
    explicit_since = (
        datetime.fromisoformat(args.since.replace("Z", "+00:00"))
        if args.since
        else None
    )
    summary = pipeline.run(
        tree=tree,
        topic=topic,
        query=arxiv_query,
        explicit_since=explicit_since,
        initial_lookback_days=int(config.get("initial_lookback_days", 7)),
        overlap_hours=int(config.get("overlap_hours", 48)),
        page_size=int(config.get("page_size", 100)),
        max_pages=int(config.get("max_pages", 5)),
        dry_run=bool(args.dry_run),
        commit_watermark=False,
    )

    if not args.dry_run:
        revision = int(tree.construction_metadata.get("online_revision", 0))
        safe_topic = re.sub(r"[^A-Za-z0-9_-]+", "_", topic).strip("_")
        stem = f"{safe_topic}_online_v{revision:04d}"
        artifacts = tree.write_artifacts(str(output_dir), stem)
        _atomic_write_json(active_tree_path, tree.to_dict())

        article_update_summary: Dict[str, object] = {
            "enabled": article_update_enabled,
            "routes": [],
            "target_node_ids": [],
        }
        if article_update_enabled:
            assert article_seed_path is not None
            assert article_active_path is not None
            assert article_output_dir is not None
            article_tree = _load_article_tree(
                article_active_path, article_seed_path
            )
            accepted_set = {
                str(paper_id)
                for paper_id in summary.get("accepted_paper_ids", [])
                if str(paper_id)
            }
            changed_ids = summary.get(
                "changed_paper_ids",
                summary.get("accepted_paper_ids", []),
            )
            accepted_work_ids = [
                str(paper_id)
                for paper_id in changed_ids
                if str(paper_id) in accepted_set
            ]
            if accepted_work_ids:
                existing_article_ids = [
                    evidence_id
                    for node_id in article_tree.subsection_ids()
                    for evidence_id in article_tree.nodes[node_id].evidence_ids
                ]
                article_paper_ids = []
                for work_id in accepted_work_ids:
                    paper = state_store.get_paper(work_id)
                    if paper is None:
                        article_paper_ids.append(work_id)
                        continue
                    article_paper_ids.append(
                        online_db.preferred_paper_id(
                            paper,
                            existing_tree_ids=existing_article_ids,
                        )
                    )
                article_paper_ids = list(dict.fromkeys(article_paper_ids))

                # The writer sees both retrieval-tree evidence and papers already
                # assigned to article subsections. This keeps local regeneration
                # grounded in the same incremental corpus as ResearchTree.
                research_pool_ids = list(
                    dict.fromkeys(
                        list(tree.evidence_paper_ids())
                        + existing_article_ids
                        + article_paper_ids
                    )
                )
                writer_provider_config = _path(
                    config_dir,
                    config.get(
                        "article_writer_provider_config",
                        config.get("provider_config", "providers.local.json"),
                    ),
                )
                writer_provider = resolve_provider(
                    provider=str(
                        config.get(
                            "article_writer_provider",
                            config.get("provider", ""),
                        )
                    ),
                    config_path=str(writer_provider_config),
                )
                # Import lazily so discovery/tree-only dry runs do not require
                # the optional writing stack or an API key.
                from src.agents.writer import subsectionWriter

                writer = subsectionWriter(
                    writer_provider.model,
                    writer_provider.api_key,
                    writer_provider.api_url,
                    online_db,
                )
                illustrator = None
                if bool(config.get("enable_article_figures", False)):
                    image_provider = resolve_image_provider(
                        provider=str(
                            config.get(
                                "article_image_provider",
                                config.get("image_provider", ""),
                            )
                        ),
                        config_path=str(writer_provider_config),
                    )
                    if image_provider is None:
                        raise ValueError(
                            "enable_article_figures=true but no image provider "
                            "is configured. Set article_image_provider or "
                            "active_image_provider in providers.local.json."
                        )
                    vision_provider = resolve_vision_provider(
                        provider=str(
                            config.get(
                                "article_vision_provider",
                                config.get("vision_provider", ""),
                            )
                        ),
                        config_path=str(writer_provider_config),
                    )
                    illustrator = IllustratorAgent(
                        writer.api_model,
                        image_api_key=image_provider.api_key,
                        image_model=image_provider.model,
                        image_api_url=image_provider.api_url,
                        image_provider=image_provider.backend,
                        image_size=image_provider.size,
                        image_quality=image_provider.quality,
                        image_timeout=int(
                            config.get("article_image_timeout", 180)
                        ),
                        max_images_per_topic=int(
                            config.get("article_max_figures_per_update", 0)
                        ),
                        inspector_model=(
                            vision_provider.model if vision_provider else ""
                        ),
                        inspector_api_url=(
                            vision_provider.api_url if vision_provider else ""
                        ),
                        inspector_api_key=(
                            vision_provider.api_key if vision_provider else ""
                        ),
                    )
                article_updater = OnlineArticleTreeUpdater(
                    online_db,
                    subsection_match_threshold=float(
                        config.get("article_subsection_match_threshold", 0.42)
                    ),
                    section_match_threshold=float(
                        config.get("article_section_match_threshold", 0.35)
                    ),
                    match_margin=float(
                        config.get("article_match_margin", 0.02)
                    ),
                )
                article_result = article_updater.regenerate(
                    tree=article_tree,
                    writer=writer,
                    topic=topic,
                    paper_ids=article_paper_ids,
                    research_pool_ids=research_pool_ids,
                    rag_num=int(config.get("article_rag_num", 12)),
                    subsection_len=int(
                        config.get("article_subsection_len", 700)
                    ),
                    saving_path=str(article_output_dir),
                    illustrator_agent=illustrator,
                    max_supporting_evidence_per_subsection=int(
                        config.get(
                            "article_max_supporting_evidence_per_subsection",
                            3,
                        )
                    ),
                    max_supporting_evidence_owners=int(
                        config.get("article_max_supporting_evidence_owners", 4)
                    ),
                    evidence_strategy=str(
                        config.get("article_evidence_strategy", "phase_aware")
                    ),
                )
                article_stem = (
                    f"{safe_topic}_online_article_v{article_tree.version:04d}"
                )
                article_artifacts = article_tree.write_artifacts(
                    str(article_output_dir), article_stem
                )
                _atomic_write_json(
                    article_active_path, article_tree.to_dict()
                )
                article_update_summary.update(
                    {
                        "routes": article_result["routes"],
                        "target_node_ids": article_result["target_node_ids"],
                        "article_paper_ids": article_paper_ids,
                        "active_article_tree_path": str(article_active_path),
                        "tree_artifacts": article_artifacts,
                        "figure_generation": article_tree.generation_metadata.get(
                            "last_targeted_figure_generation", {}
                        ),
                    }
                )
                writer_result = article_result.get("writer_result")
                if isinstance(writer_result, (tuple, list)) and len(writer_result) >= 6:
                    survey_path = article_output_dir / f"{article_stem}_survey.md"
                    references_path = (
                        article_output_dir / f"{article_stem}_references.json"
                    )
                    survey_path.write_text(
                        str(writer_result[4] or ""), encoding="utf-8"
                    )
                    _atomic_write_json(
                        references_path,
                        dict(writer_result[5] or {}),
                    )
                    article_update_summary.update(
                        {
                            "survey_path": str(survey_path),
                            "references_path": str(references_path),
                        }
                    )
            else:
                article_update_summary["skipped_reason"] = (
                    "no_new_or_updated_papers"
                    if accepted_set
                    else "no_accepted_papers"
                )
        summary["article_update"] = article_update_summary
        state_store.set_sync_state(
            "arxiv",
            str(summary["query_key"]),
            str(summary["watermark_to_commit"]),
            metadata={
                "query": arxiv_query,
                "last_discovered_count": summary["discovered_count"],
                "last_accepted_count": summary["accepted_count"],
                "article_target_count": len(
                    summary["article_update"].get("target_node_ids", [])
                ),
            },
        )
        summary["active_research_tree_path"] = str(active_tree_path)
        summary["tree_artifacts"] = artifacts
    else:
        summary["article_update"] = {
            "enabled": article_update_enabled,
            "skipped_reason": "dry_run",
        }
    manifest_path = output_dir / (
        "online_update_dry_run.json"
        if args.dry_run
        else f"online_update_v{int(tree.construction_metadata.get('online_revision', 0)):04d}.json"
    )
    _atomic_write_json(manifest_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nManifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
