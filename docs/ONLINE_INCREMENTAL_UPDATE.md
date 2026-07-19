# Incremental online update

This first online layer is deliberately independent from the existing Graph,
`tree`, and `mess_tree` retrieval modes. It implements:

```text
arXiv discovery -> SQLite metadata/idempotency -> Delta FAISS
    -> ResearchTree -> ArticleStructureTree routing -> local subsection regeneration
```

The retrieval tree and article tree remain separate structures.  The first one
records how new papers relate to the research trajectory; the second one owns
stable section/subsection IDs and generated prose.  A paper accepted by the
ResearchTree pipeline is routed independently to the best existing subsection,
or to an automatically created subsection when no match clears the threshold.
Only inserted or content-updated papers enter the generation-side route; papers
seen again through the overlap window are retained in the audit summary but do
not trigger another subsection rewrite.  Evidence has two deliberately
different roles in the article tree:

- `primary_evidence_ids` is a one-owner map.  Every paper has at most one
  primary subsection, and version updates invalidate only that subsection.
- `generation_evidence_ids` is the context actually sent to the subsection
  writer.
- `supporting_evidence_ids` records cross-subsection support and is not used
  to decide online invalidation.
- `evidence_ids` remains a backward-compatible union view.

This split preserves useful cross-subsection evidence without allowing one
paper to fan out into dozens of online regeneration targets.  Trees written
before schema `1.1` are migrated deterministically: the first subsection
occurrence becomes the primary owner and the remaining occurrences stay
supporting evidence.  If an otherwise empty subsection would lose all
context because the soft per-paper support cap was reached, one fallback
supporting paper is retained; this does not create an additional online target.

The writer supports two evidence policies for experiments:

- `split_fields`: persist independent primary, generation, and supporting
  views; full generation keeps the top-`rag_num` context for every subsection.
- `phase_aware`: keep the same full context during initial generation, but
  compact only the targeted leaves during an online regeneration.
- `hybrid`: use the explicit three views from `split_fields` together with the
  phase-aware online context compaction.

The latter is the lower-migration option; both policies use the same primary
owner map for online routing.

## Storage

The update state is split into three artifacts:

- `papers.sqlite3`: normalized papers, source/version aliases, statuses, and
  synchronization watermarks;
- `delta_abs.faiss`: vectors for papers discovered after the frozen base
  database;
- `delta_abs_metadata.json`: the Delta FAISS vector-id map and content hashes.

The old `faiss_paper_abs_embeddings.bin` remains read-only. Queries through the
online facade search both base and delta indexes and merge results with
reciprocal-rank fusion.

arXiv versioned identifiers are normalized to one stable work ID, for example:

```text
2103.14030v1 -> arxiv:2103.14030
2103.14030v2 -> arxiv:2103.14030
```

The SQLite alias table retains both versioned source IDs, so an existing MESS
tree node using `2103.14030v1` is not duplicated by a later online update.

## ResearchTree policy

`OnlineResearchTreeUpdater` never reparents an existing paper. A newly found
paper is:

1. attached as a primary child only when the parent match is sufficiently
   strong and a relation judge accepts the limitation-to-solution edge;
2. attached as a provisional child only when `relation_mode=embedding`;
3. stored as `supporting_nodes` by default when there is no relation judge.

This conservative default avoids fabricating causal edges during unattended
scheduled runs. Supporting nodes can be promoted in a later verified pass.

## One-shot command

Copy `configs/online.example.json`, edit the database and ResearchTree paths,
then run from the MESS directory:

```powershell
python scripts/online/update_once.py `
  --config configs/online.example.json
```

Use `--dry_run` to fetch, normalize, and score candidates without mutating the
SQLite store, Delta index, or active ResearchTree:

```powershell
python scripts/online/update_once.py `
  --config configs/online.example.json `
  --dry_run
```

The example uses `relation_mode=supporting`. The other modes are:

- `supporting`: no unverified primary edge; safest unattended mode;
- `embedding`: high-confidence semantic matches become provisional primary
  edges with `verified=false`;
- `llm`: use the configured provider to verify limitation-to-solution edges.

The active tree is written to `active_research_tree_path`; versioned JSON,
Markdown, Mermaid, and a run manifest are written to `output_dir`.

Set `enable_article_update=true` to enable the generation-side maintenance
stage.  Configure `seed_article_tree_path`, `active_article_tree_path`, and
`article_output_dir` in the same JSON file.  The run then:

1. maps accepted paper IDs to existing article subsections using semantic
   matching;
2. creates a new subsection/section for an unmatched paper;
3. sends only affected subsection IDs to `subsectionWriter`, while preserving
   the content and stable IDs of unaffected leaves;
4. optionally sends those same affected leaves to the configured
   `IllustratorAgent`; each leaf gets at most one persistent figure artifact,
   stored under `article_output_dir/fig/` and recorded in
   `ArticleNode.figure_artifacts`;
5. writes a versioned article tree plus `*_survey.md` and
   `*_references.json` before committing the arXiv watermark.

Raster figures are opt-in because they may incur an additional API charge. Add
the following fields to the online JSON after configuring the corresponding
profiles in `providers.local.json`:

```json
{
  "enable_article_figures": true,
  "article_image_provider": "openai_image",
  "article_vision_provider": "",
  "article_max_figures_per_update": 1,
  "article_image_timeout": 180
}
```

`article_image_provider` selects an entry in `image_providers`; the optional
vision provider only checks generated raster text and formulas. If a figure
call fails, the structural Mermaid/TikZ/table view is retained and the
artifact is marked `failed`, so a later affected update can retry it. If a
later run sees the same subsection content and an existing clean raster, it
reuses the file without another image API call. Unaffected subsections and
their figure hashes are not touched.

`--dry_run` deliberately stops before this stage, so it does not call the
writing provider or mutate either active tree.

The article-update configuration can optionally override the supporting
evidence bounds:

```json
{
  "article_max_supporting_evidence_per_subsection": 3,
  "article_max_supporting_evidence_owners": 4,
  "article_evidence_strategy": "phase_aware"
}
```

## Scheduling on Windows

Use Windows Task Scheduler to invoke the one-shot command daily or weekly.
Because the job is idempotent, overlapping arXiv windows do not duplicate
papers or tree nodes. A failed run does not advance the source watermark.
