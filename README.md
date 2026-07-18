# MESS

> This release contains two switchable tree experiments. `tree` performs online
> depth-first retrieval and construction. The current default, `mess_tree`, keeps
> original MESS Phase-1/2 retrieval and replaces only Phase-3 graph grouping with
> a unique-parent tree backbone plus sparse, non-traversal cross-links. The
> original MESS path remains available with `--retrieval_mode graph`.

Tree implementation documentation:

- `docs/TREE_METHOD_ARCHITECTURE.md`: method, design boundaries, and hypotheses;
- `docs/SOURCE_CODE_WALKTHROUGH.md`: original and new source files, call relations;
- `docs/RUN_AND_EXPERIMENTS.md`: commands, outputs, and fair ablation protocol.
- `docs/ONLINE_INCREMENTAL_UPDATE.md`: arXiv + SQLite + Delta FAISS + ResearchTree
  incremental update.

API/model profiles are edited in `configs/providers.local.json`. Text, raster
image, and visual-inspection APIs are kept in separate `providers`,
`image_providers`, and `vision_providers` blocks. Switch them with `--provider
NAME`, `--image_provider NAME`, and `--vision_provider NAME`; the local file is
ignored by git and keys are never written to experiment manifests.

MESS is a paper-aligned implementation of Multimodal Evolutionary Survey Synthesis. The codebase is organized around the paper pipeline:

1. Agent-driven semantic expansion with anti-drift criticism.
2. Limitation-driven recursive retrieval with causal edges.
3. Evolutionary graph construction for branch-aware survey planning.
4. Multimodal academic synthesis with diagrams and vision-based checking.

## Repository Layout

```text
MESS/
  main.py                         # Main MESS pipeline
  src/
    agents/
      researcher.py               # Phase 1/2 retrieval + optional temporal strata
      tree_researcher.py          # Depth-first limitation-to-solution retrieval
      tree_builder.py             # MESS Phase-3 pool-to-tree construction
      graph_builder.py            # Phase 3 evolutionary graph construction
      outline_writer.py           # Outline generation
      writer.py                   # Section writing and refinement
      illustrator.py              # Multimodal diagram generation/checking
    database.py                   # Local FAISS retrieval database wrapper
    research_tree.py              # Tree backbone, supporting nodes, sparse links
    tree_evidence.py              # Route to paths + bounded direct link evidence
    latex_converter.py            # Markdown-to-LaTeX conversion
    model.py                      # OpenAI-compatible chat API wrapper
    prompt.py                     # Main writing prompts
    provider_config.py            # Local API/model profile loader
    utils.py
  scripts/
    evaluation/
      evaluation_deep.py          # Deep textual + visual judge evaluation
      eval_full_metrics.py        # LID and SDR metrics
      evaluate_citation_prf_none.py
      eval_image_metrics.py       # CSA/VPC/VHA/VID image-only evaluation
    experiments/
      ablation.py                 # no_researcher/no_recursive/no_iteration/no_graph
      run_depth3.py               # Depth-3 recursive retrieval experiment
      demo_depth_tree.py          # Offline deterministic tree demo
      run_tree_retrieval.py       # Real retrieval-only tree run
      run_mess_tree_retrieval.py  # Original MESS retrieval + Phase-3 tree
      compare_tree_graph.py       # Frozen-seed graph/tree comparison
  tests/test_research_tree.py     # Offline tree invariants and routing tests
  configs/providers.local.json    # Local switchable provider profiles (gitignored)
  docs/                           # Architecture, source walkthrough, experiments
  database/README.md              # Required retrieval DB files
  model/README.md                 # Optional local model assets
```

## Setup

```bash
cd MESS
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill each profile's `api_key` directly, or leave it empty and set the named
`api_key_env` environment variable. Empty `active_image_provider` and
`active_vision_provider` values keep figure generation and visual checking
disabled. Text and vision endpoints use OpenAI-compatible Chat Completions;
image profiles support the `openai_images` and `chat_completions` backends.

The retrieval database is not included in this zip because it is large. Put these files under `database/`:

```text
arxiv_paper_db.json
arxivid_to_index_abs.json
faiss_paper_abs_embeddings.bin
faiss_paper_title_embeddings.bin
```

## Run

```bash
export MESS_API_KEY=your_text_api_key

python main.py \
  --topic "large language model agents" \
  --saving_path ./new_output \
  --db_path ./database \
  --provider deepseek_official
```

To enable configured raster figures and independent visual QA, set
`active_image_provider` and `active_vision_provider` in the JSON or add
`--image_provider openai_image --vision_provider openai_vision`.

For online article updates, use the same profiles with
`enable_article_figures=true` and `article_image_provider` in
`configs/online.example.json`. The online path stores one figure artifact per
affected subsection and reuses clean assets on repeated updates.

For batch generation:

```bash
python main.py --topic_file topics.txt --saving_path ./new_output --db_path ./database
```

Generated Markdown and JSON files are written to `saving_path`. Full runs also create LaTeX-ready diagram assets under `saving_path/fig`.

For the incremental online prototype, copy `configs/online.example.json`,
edit the local paths and provider profile, and run:

```powershell
python scripts/online/update_once.py --config configs/online.example.json
```

With `enable_article_update=true`, the same command also routes accepted
papers into the persistent `ArticleStructureTree` and regenerates only the
affected subsections.  The active article tree and the versioned survey are
written under `active_article_tree_path` and `article_output_dir`.

To add an auditable historical-coverage channel to both graph and tree modes,
enable `--temporal_stratified_retrieval`. It expands the FAISS shortlist,
selects foundation/development/recent strata using topic relevance and future
support, and writes a `*_temporal_retrieval.json` audit file. The flag is off by
default so the original MESS retrieval remains the baseline.

## Experiments

Textual ablations:

```bash
python scripts/experiments/ablation.py \
  --topic "large language model agents" \
  --ablation_mode no_recursive \
  --saving_path ./new_output \
  --db_path ./database
```

Supported ablations are `no_researcher`, `no_recursive`, `no_iteration`, and `no_graph`.

Depth-3 recursive retrieval:

```bash
python scripts/experiments/run_depth3.py \
  --topic "large language model agents" \
  --saving_path ./new_output \
  --db_path ./database
```

## Evaluation

Comprehensive textual and visual evaluation:

```bash
export MESS_JUDGE_API_KEY=your_judge_api_key

python scripts/evaluation/evaluation_deep.py \
  --saving_path ./new_output \
  --topic "large language model agents" \
  --model gpt-4o \
  --vision_model gpt-4o
```

LID and SDR:

```bash
python scripts/evaluation/eval_full_metrics.py \
  --results_dir ./new_output \
  --db_path ./database \
  --api_key "$MESS_JUDGE_API_KEY"
```

Citation precision/recall/F1:

```bash
python scripts/evaluation/evaluate_citation_prf_none.py \
  --results_dir ./new_output \
  --db_path ./database \
  --api_key "$MESS_JUDGE_API_KEY"
```

Image-only CSA/VPC/VHA/VID evaluation:

```bash
python scripts/evaluation/eval_image_metrics.py \
  --image_dir ./new_output/fig \
  --api_key "$MESS_JUDGE_API_KEY"
```

## Notes

- Mermaid PDF rendering requires `mmdc` from `@mermaid-js/mermaid-cli`.
- LaTeX export requires a local LaTeX toolchain if you want to compile the generated `.tex`.
- Large databases, model weights, generated outputs, caches, and secrets are intentionally excluded from the release zip.
