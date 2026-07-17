# A Dual-Tree Framework for Deep and Online Literature Surveys

**Working title.** The final method name is still open.  This draft uses
`DualTree-MESS` as a temporary name.

> **Draft status.** This is a method-and-experiment draft for the AAAI
> submission.  Results marked `[TBD]` are intentional placeholders.  The
> preliminary online sanity run is included only to document what is already
> executable; it is not a substitute for the controlled graph/tree comparison
> and ablation study.

## Abstract

Automatically generated literature surveys are usually organized around a flat
retrieval pool or a graph whose structure is difficult to maintain after new
papers arrive.  These designs create two problems.  First, a subsection can
receive many semantically similar papers without a persistent account of which
limitation each paper addresses.  Second, an online update can change the
evidence used by one paragraph while silently changing the global article
organization.

We present `DualTree-MESS`, a dual-tree framework for deep and online literature
surveys.  The first tree, `ResearchTree`, represents limitation-to-solution
trajectories.  It performs depth-first expansion under explicit depth, branch,
and node budgets, preserves relation scores and rationales, and exposes
complete root-to-leaf paths as retrieval evidence.  A sparse cross-link layer
retains useful secondary relations without turning the main structure into an
unmaintainable graph.  The second tree, `ArticleStructureTree`, represents the
stable structure of the generated survey.  New or updated papers are routed to
existing subsections by semantic matching or create a new subsection when no
match is sufficiently confident.  Only affected subsections are regenerated.

For online maintenance, we combine arXiv discovery, canonical paper IDs,
SQLite metadata and watermark state, a Delta FAISS index, ResearchTree
updates, and ArticleStructureTree-local generation.  The two trees are
persisted independently, so a retrieval update does not require renumbering or
regenerating the entire article.  On a preliminary real run over a
vision-transformer topic, the system processed six newly discovered papers,
expanded the article tree from 28 to 34 subsections, generated a complete
updated survey, and performed an idempotent second run without additional
writing calls.  A full-text DeepSurvey evaluation obtained a preliminary
average of 4.57/5.0.  Controlled graph/tree comparisons, maintenance
benchmarks, citation-ID binding, visual evaluation, and dataset/metric-table
experiments remain to be completed.

## 1. Introduction

Literature surveys are not only collections of relevant papers.  A useful
survey must explain how a field evolves, why a method was introduced, which
limitation it addresses, and how the remaining limitations motivate future
work.  This requirement makes retrieval structure important: a paragraph
about a method should be grounded in the trajectory that makes the method
meaningful, rather than in an undifferentiated nearest-neighbor list.

MESS provides a strong starting point for this problem through semantic
retrieval, recursive research, outline generation, subsection writing, and
LLM-based evaluation [CIT-MESS].  Its graph-oriented organization is useful for
representing multiple relations, but a graph is difficult to use as a stable
generation interface.  A graph can contain several competing routes to the
same paper, and a subsection-level retriever can repeatedly expose the same
papers from different branches.  The resulting context may be redundant,
while the article structure itself is regenerated from scratch.

We address this problem with two deliberately decoupled trees:

1. **ResearchTree** stores the evolution of research evidence.  Its main
   edges are audited limitation-to-solution relations with one parent per
   paper, explicit depth, and explicit budget constraints.  Secondary
   relations are retained as sparse cross-links or supporting evidence.
2. **ArticleStructureTree** stores the organization of the survey article.
   Sections and subsections have stable IDs, evidence ownership, generated
   content, revision numbers, and dirty status.  An online update routes only
   changed evidence to affected leaves.

The separation is important.  A retrieval relation does not have to become a
paragraph boundary, and a paragraph update does not require rebuilding the
research trajectory.  The two structures communicate through paper IDs and
selected evidence paths, not through a single highly coupled graph.

### Contributions

This paper makes the following contributions.

1. We introduce a persistent, depth-first `ResearchTree` for survey retrieval,
   with limitation extraction, relation auditing, temporal constraints, budget
   control, root-to-leaf evidence paths, and sparse cross-links.
2. We introduce an `ArticleStructureTree` that separates article organization
   from retrieval structure and supports semantic subsection routing, automatic
   subsection creation, stable IDs, and local regeneration.
3. We implement an online maintenance pipeline combining arXiv discovery,
   SQLite idempotency and watermarks, Delta FAISS, ResearchTree updates, and
   ArticleStructureTree updates.
4. We define a controlled evaluation protocol for content quality, structural
   coherence, retrieval evidence, update cost, and idempotent maintenance.

## 2. Problem Definition

Let a survey topic be \(q\), a paper collection be \(\mathcal{P}\), and a
generated article be \(A\).  A survey system must select evidence
\(\mathcal{E}\subseteq\mathcal{P}\), organize it into an interpretable
research structure \(R\), organize the article into sections and subsections
\(S\), and generate prose \(A(S,\mathcal{E})\).

The offline problem is:

\[
\max_{R,S,A} \quad
\mathrm{Relevance}(A,q)
 + \mathrm{Depth}(A,R)
 + \mathrm{Coverage}(A,\mathcal{P})
 - \mathrm{Redundancy}(A)
\]

subject to a retrieval budget, a generation context budget, and structural
constraints such as temporal validity and at most one primary parent per
ResearchTree node.

The online problem introduces a sequence of paper arrivals
\(\Delta\mathcal{P}_t\).  The system should update:

\[
(R_t,S_t,A_t)
\rightarrow
(R_{t+1},S_{t+1},A_{t+1})
\]

while preserving stable article node IDs and avoiding unnecessary rewriting.
The desired update cost depends on the changed evidence and affected
subsections, rather than on the size of the entire historical article.

## 3. Method

### 3.1 System Overview

The complete pipeline is:

```text
Topic
  -> MESS semantic retrieval and anti-drift expansion
  -> ResearchTree construction
  -> root-to-leaf evidence routing
  -> outline generation
  -> ArticleStructureTree construction
  -> subsection writing
  -> survey and references

Online:
arXiv Atom feed
  -> canonical paper normalization
  -> SQLite upsert and alias resolution
  -> Delta FAISS upsert
  -> ResearchTree update
  -> ArticleStructureTree routing
  -> local subsection regeneration
  -> atomic tree/artifact persistence
  -> watermark commit
```

The original MESS graph mode remains available as a baseline.  The tree mode
shares the MESS database, embedding model, outline writer, subsection writer,
and evaluation interface, so the graph/tree comparison can hold the model and
retrieval pool fixed.

### 3.2 ResearchTree: Depth-First Limitation-to-Solution Retrieval

Each `ResearchTree` node is a paper with title, abstract, date, depth, root
assignment, retrieval scores, limitation evidence, and expansion status.  Each
primary `TreeEdge` stores:

- parent and child paper IDs;
- the limitation that the child is expected to address;
- textual evidence and follow-up queries;
- semantic and relation scores;
- LLM verification status;
- temporal validity and causal-edge support.

The construction process has four stages.

#### Anchor pool and root selection

MESS Phase 1 obtains a topic-relevant anchor pool and can optionally perform
temporal stratification.  The temporal channel selects foundation,
development, and recent candidates using topic relevance, future support, and
diversity.  This reduces the risk that a large recent cluster hides
historically important papers.

Roots are selected from the complete candidate pool using topic relevance,
future support, temporal headroom, and embedding diversity.  The root policy
is not simply “the earliest paper” or “the top FAISS result”; it is intended to
provide several distinct starting trajectories under a fixed root budget.

#### Limitation extraction

For a current paper \(p\), an LLM extracts one central, technically specific
limitation \(l(p)\), supporting evidence, and a small set of follow-up queries.
Using one primary limitation keeps the expansion decision auditable and gives
the next retrieval step a well-defined target.

#### Candidate retrieval and relation judgment

The follow-up queries retrieve candidates from the MESS FAISS index.  Candidate
lists are merged by reciprocal rank rather than by assuming that raw scores
from different queries are directly comparable.  Existing papers, temporally
invalid papers, and candidates that exceed the depth or node budget are
filtered.

The relation judge decides whether a candidate directly solves the extracted
limitation.  In verified mode, only accepted relations become primary
limitation-to-solution edges.  In the conservative online default
(`relation_mode=supporting`), papers that are relevant but not causally
verified are stored as supporting evidence rather than fabricated primary
edges.

#### Depth-first expansion and invariants

The tree expands a selected child subtree before moving to the next sibling.
This depth-first policy exposes a complete evolution trajectory and prioritizes
depth over uncontrolled breadth.  The main invariants are:

1. a primary paper has at most one primary parent;
2. child depth is parent depth plus one;
3. known dates cannot move backward along a primary edge;
4. the node budget, branch width, and maximum depth are enforced;
5. malformed or empty relation output stops expansion instead of fabricating
   an edge.

Sparse cross-links preserve useful non-tree relations.  They do not participate
in depth-first expansion or article-section ownership, which keeps the main
structure easy to inspect and maintain.

### 3.3 Path Evidence Routing

A tree by itself does not guarantee focused generation.  If every subsection
retrieves from all tree nodes, the context-window problem remains.  We
therefore construct route documents from complete root-to-leaf paths:

```text
paper title + abstract
  + limitation
  + relation rationale
  + child response
  + path metadata
```

For a section or subsection description \(d\), the evidence router ranks route
documents by semantic similarity to \(d\), selects a small number of complete
paths, and optionally adds a bounded number of direct cross-link neighbors.
The route budget is applied before the final paper-level ranking.  Consequently,
the writer sees a small number of coherent trajectories rather than a large
flat pool.

### 3.4 ArticleStructureTree

`ArticleStructureTree` is a persistent intermediate representation for the
article itself.  It contains:

- one stable article root;
- stable section and subsection IDs;
- titles and descriptions;
- evidence paper IDs;
- generated content and content hashes;
- clean/dirty status;
- revision and creation versions;
- generation metadata and update logs.

The retrieval tree and article tree are intentionally not merged.  A research
trajectory can support several article subsections, and an article subsection
can summarize more than one trajectory.  The interface between them is the
paper/evidence ID set and the route-aware evidence selector.

### 3.5 Semantic Routing and Local Regeneration

When a new or changed paper arrives, `ArticleStructureRouter` builds semantic
profiles for existing subsection and section nodes.  The paper is routed to
the best subsection if:

\[
s_1 \geq \tau_{\mathrm{sub}}
\quad \land \quad
s_1-s_2 \geq \delta
\]

Otherwise, if the best section exceeds \(\tau_{\mathrm{sec}}\), a new
subsection is created under that section.  If neither condition is met, a new
“emerging research directions” section and subsection are created.

The current implementation defaults are:

```text
subsection threshold = 0.42
section threshold    = 0.35
match margin         = 0.02
article RAG budget   = 12 papers
subsection target    = 700 (prompt length parameter)
```

These values are configuration parameters and will be tuned only through the
planned ablation study.

The writer receives:

- the complete stable article outline;
- the research evidence pool;
- target subsection IDs;
- forced evidence IDs for newly routed papers.

Untargeted clean subsections retain their previous content.  A newly created
or dirty empty subsection is included automatically.  The writer produces a
new full-document artifact for convenience, but only target leaves receive
new content and revision numbers in the ArticleStructureTree.

If a paper already belongs to one or more article subsections, a later source
version refreshes those existing owners in place rather than semantically
moving the paper and leaving stale prose behind.

### 3.6 Online Incremental Maintenance

The current online implementation uses arXiv as the discovery source.  Each
record is canonicalized to a stable work ID, for example:

```text
2103.14030v1 -> arxiv:2103.14030
2103.14030v2 -> arxiv:2103.14030
```

SQLite stores normalized records, source/version aliases, statuses, content
hashes, and per-query synchronization watermarks.  The frozen MESS FAISS
indices remain read-only.  New or changed papers are embedded into a Delta
FAISS index; base and delta search results are merged with reciprocal rank
fusion.

An online update is committed in this order:

1. discover papers in the watermark overlap window;
2. filter candidates semantically;
3. upsert SQLite records and aliases;
4. upsert changed papers into Delta FAISS;
5. update ResearchTree;
6. route changed papers into ArticleStructureTree;
7. regenerate only target subsections;
8. write versioned ResearchTree and ArticleStructureTree artifacts;
9. atomically update active-tree files;
10. commit the arXiv watermark.

If generation fails before step 10, the watermark is not advanced.  A retry
with no committed watermark treats the accepted papers as pending work so that
the article stage can resume without losing the update.

The current command is a one-shot process and can be scheduled by Windows Task
Scheduler.  Multi-source discovery and a long-running service are future
extensions, not claims of the current implementation.

## 4. Experimental Protocol

### 4.1 Research Questions

We will answer the following research questions.

**RQ1. Retrieval quality.** Does the depth-first ResearchTree produce more
coherent limitation-to-solution trajectories than the MESS graph baseline?

**RQ2. Generation quality.** Does route-aware evidence and a stable
ArticleStructureTree improve survey quality and reduce redundant context?

**RQ3. Efficiency.** Does the tree reduce generation time, LLM calls, and
context tokens relative to graph retrieval and full article regeneration?

**RQ4. Maintainability.** Can new papers be incorporated with local updates
while preserving stable article structure and unchanged subsection content?

**RQ5. Mechanism.** Which components—depth-first expansion, limitation
judgment, route evidence, temporal strata, article routing, or Delta FAISS—are
responsible for the observed gains?

### 4.2 Data and Reproducibility

The current local MESS database contains 537,665 paper records and frozen
title/abstract FAISS indices.  The primary topic is:

```text
Vision Transformers for Image Recognition
```

The online sanity run used:

```text
source: arXiv
query: cat:cs.CV AND all:"vision transformer"
window: 2026-07-16 onward
discovered papers: 6
accepted papers: 6
embedding: nomic-ai/nomic-embed-text-v1
relation mode: supporting
```

The final paper will report all topics, dates, provider/model profiles, random
seeds where applicable, prompt versions, retrieval budgets, and API/token
budgets in an experiment manifest.

### 4.3 Baselines

All graph/tree comparisons must use the same:

- topic and Phase-1 candidate pool;
- embedding model and database;
- relation model and provider;
- writer model and prompt;
- subsection budget and target length;
- evaluation judge.

Required baselines are:

1. **MESS Graph.** Original MESS graph construction and generation path.
2. **MESS Tree/`mess_tree`.** The original MESS-style tree construction, if
   retained in the final code path.
3. **Our ResearchTree + flat evidence.** Tests the retrieval tree without
   route-aware evidence.
4. **Our DualTree-MESS.** ResearchTree plus ArticleStructureTree and route
   evidence.
5. **Full regeneration online.** Every update rebuilds the article.
6. **Local regeneration online.** The proposed changed-subsection update.

### 4.4 Metrics

#### Survey quality

- DeepSurvey: Objective Clarity;
- Classification-Evolution Coherence;
- Dataset & Metric Coverage;
- In-depth Comparison;
- Critical Analysis;
- Research Gaps;
- Future Work;
- mean textual score;
- human pairwise preference `[TBD]`.

The visual metrics—CSA, VPC, VHA, and VID—will be evaluated separately with a
vision-capable judge.  DeepSeek text-only runs are not visual evaluations.

#### Retrieval and structure

- topic relevance of selected evidence;
- limitation-to-solution relation acceptance rate;
- causal-edge support ratio;
- verified-edge ratio;
- temporal violation count;
- duplicate evidence ratio;
- root-to-leaf path completeness;
- mean and maximum tree depth;
- branch width and node budget utilization;
- cross-link count and cross-link coverage;
- subsection evidence coverage;
- percentage of papers assigned to exactly one primary route.

#### Maintenance and cost

- end-to-end wall-clock time;
- retrieval time;
- article routing time;
- writing time;
- number of API requests;
- input/output token counts;
- peak context length;
- number and fraction of affected subsections;
- number of unchanged subsection hashes;
- Delta FAISS insertion/search time;
- SQLite upsert time;
- repeated-run duplicate count;
- recovery success after an interrupted run.

Citation precision/recall will be reported only after paper-ID binding is
implemented.  The current title-matching mechanism must not be treated as a
final citation metric.

## 5. Results

### 5.1 Preliminary Executable Sanity Run

The current implementation has completed a real online run for the
vision-transformer topic:

| Quantity | Preliminary value |
|---|---:|
| arXiv candidates discovered | 6 |
| candidates accepted | 6 |
| initial article subsections | 28 |
| final article subsections | 34 |
| newly routed subsection targets | 6 |
| active article tree dirty leaves after writing | 0 |
| full survey generated | yes |
| second-run writing calls | 0 |
| full-text DeepSurvey average | 4.57/5 |
| visual score | not evaluated |

This table demonstrates end-to-end execution and idempotence.  It is not a
controlled comparison and will be replaced or supplemented by the final
multi-topic experiment.

### 5.2 Graph versus Dual-Tree Comparison

**Table 2. Controlled graph/tree comparison.**

| Method | Objective | Coherence | Dataset/Metric | Comparison | Critical | Gaps | Future | Mean | Time | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MESS Graph | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| MESS Tree | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| DualTree-MESS | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

### 5.3 Online Maintenance Comparison

**Table 3. Full regeneration versus local update.**

| Setting | Papers added | Subsections regenerated | Total subsections | API calls | Wall time | Unchanged hashes |
|---|---:|---:|---:|---:|---:|---:|
| Full article regeneration | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| DualTree local regeneration | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

The expected result is that local regeneration scales with affected
subsections, while preserving stable section/subsection IDs and clean content
outside the update targets.

### 5.4 Failure and Recovery

**Table 4. Idempotence and interrupted-run recovery.**

| Test | Expected | Observed |
|---|---|---|
| Re-run same watermark window | no new paper insertion | [TBD / preliminary pass] |
| Re-run after Delta persistence | no duplicate vectors | [TBD / preliminary pass] |
| Re-run after article-writing failure | watermark unchanged, article stage resumes | [TBD / preliminary pass] |
| Source version update | alias preserved, owning subsection refreshed | [TBD / unit-test pass] |

## 6. Required Ablation Study

The following experiments should be run before finalizing the claims.  P0
items are required for the main paper; P1 items can be moved to the appendix
if the budget is limited.

### 6.1 P0 retrieval ablations

| ID | Variant | Removed component | Main question |
|---|---|---|---|
| R1 | Breadth-first expansion | DFS order | Is depth-first expansion responsible for better trajectory coherence? |
| R2 | Greedy expansion | budget-aware subtree completion | Does DFS outperform a locally best child policy? |
| R3 | Beam expansion | complete path commitment | Does a beam preserve breadth at the cost of depth/context? |
| R4 | Flat retrieval pool | ResearchTree structure | Are gains from structure or only from better retrieval? |
| R5 | No limitation judge | causal relation filtering | Does relation auditing prevent semantically similar but causally unsupported edges? |
| R6 | No temporal stratification | foundation/development/recent strata | Does historical coverage improve root selection? |
| R7 | No hybrid root scoring | relevance-only roots | Does future support/diversity reduce narrow recent roots? |
| R8 | No route evidence | full tree/pool evidence | Does path routing reduce redundancy and context length? |

### 6.2 P0 generation ablations

| ID | Variant | Removed component | Main question |
|---|---|---|---|
| G1 | Flat outline generation | ArticleStructureTree | Does stable article structure improve organization? |
| G2 | Global regeneration | target-node routing | Does local generation preserve quality while reducing cost? |
| G3 | Random subsection routing | semantic router | Is semantic routing better than arbitrary assignment? |
| G4 | No forced evidence | evidence injection for new papers | Are newly arrived papers reliably represented? |
| G5 | No new-subsection creation | fallback-to-existing-only | Does automatic structure growth improve coverage? |
| G6 | Full-pool RAG | route-aware evidence selector | Does path evidence reduce repeated or unrelated context? |

### 6.3 P0 online ablations

| ID | Variant | Removed component | Main question |
|---|---|---|---|
| O1 | No SQLite deduplication | canonical state store | Are repeated source windows idempotent? |
| O2 | Full FAISS rebuild | Delta FAISS | How much does incremental indexing save? |
| O3 | No watermark | committed synchronization state | Can updates resume safely after failure? |
| O4 | No dirty tracking | affected subsection set | What is the cost of global regeneration? |
| O5 | No stable IDs | persistent ArticleStructureTree IDs | Does online editing preserve article identity? |

### 6.4 P1 robustness and sensitivity studies

| ID | Sweep |
|---|---|
| S1 | maximum depth \(\{2,3,4,5\}\) |
| S2 | branch width \(\{1,2,3\}\) |
| S3 | node budget \(\{12,24,36\}\) |
| S4 | subsection threshold \(\{0.35,0.42,0.50\}\) |
| S5 | section threshold \(\{0.30,0.35,0.45\}\) |
| S6 | route evidence budget \(\{4,8,12,20\}\) |
| S7 | relation mode: supporting, embedding, verified LLM |
| S8 | update batch size and overlap-window length |

## 7. Citation, Dataset, and Visual Evaluation Plan

### 7.1 Evidence paper-ID binding

The current writer converts bracketed title strings to references through title
matching.  This can map an ambiguous or hallucinated title to the wrong paper.
The final version should instead pass evidence IDs through the writer:

```text
ArticleStructureTree evidence_ids
  -> subsection prompt evidence records
  -> generated citation token tied to paper_id
  -> reference list from the same paper_id
```

The final citation experiment will report citation precision, citation recall,
unknown-citation rate, duplicate-title rate, and paper-ID preservation after
online updates.

### 7.2 Dataset and metric table

The current DeepSurvey judge assigned `2/5` to Dataset & Metric Coverage because
datasets and metrics are mentioned in prose but not organized systematically.
The final ArticleStructureTree should add a dedicated subsection or structured
table covering:

- dataset name and domain;
- train/validation/test scale;
- task and protocol;
- metric definitions;
- representative methods;
- reported results and comparability caveats.

This change should be evaluated with the G7 dataset/metric-table ablation rather
than silently changing the current score.

### 7.3 Visual evaluation

The current DeepSeek evaluation is text-only.  A separate vision-capable
evaluation should score generated figures and rendered Mermaid diagrams on:

- cross-modal semantic alignment;
- visual professionalism and clarity;
- visual hallucination and typography;
- visual information density.

Visual scores must be reported separately from the 7 textual DeepSurvey
dimensions.

## 8. Limitations

The current implementation has several limitations.

1. The online source is currently arXiv only.  OpenAlex, Semantic Scholar, and
   Crossref adapters are not yet implemented.
2. The one-shot updater can be scheduled, but there is not yet a long-running
   service with distributed locks or multi-topic orchestration.
3. The default unattended relation mode stores unverified papers as supporting
   evidence rather than asserting causal primary edges.
4. Citation binding still uses the legacy title-matching path.
5. Dataset/metric coverage is not yet represented by a dedicated structured
   table.
6. Visual evaluation has not been executed with a vision-capable judge.
7. API cost and latency remain relevant for large update batches; the current
   implementation prioritizes correctness and resumability over aggressive
   batching.

## 9. Conclusion

We presented a dual-tree architecture for deep and online literature surveys.
ResearchTree makes the retrieval trajectory explicit, depth-first, budgeted,
and auditable.  ArticleStructureTree makes the generated article persistent,
stable, and locally updateable.  SQLite, Delta FAISS, canonical IDs, and
watermarks connect the two trees to an incremental arXiv ingestion loop.

The current system has completed an end-to-end real update and an idempotent
repeat run.  The preliminary full-text DeepSurvey score matches the previously
observed tree result, suggesting that the online and article-tree layers have
not introduced a quality regression.  The next stage is controlled evaluation:
graph/tree comparisons, depth and routing ablations, full-versus-local
maintenance benchmarks, paper-ID citation binding, dataset/metric tables, and
visual assessment.

## Appendix A. Implementation-to-Paper Mapping

| Paper concept | Implementation |
|---|---|
| Persistent retrieval tree | `src/research_tree.py` |
| Depth-first expansion | `src/agents/tree_researcher.py` |
| MESS-style causal tree construction | `src/agents/tree_builder.py` |
| Route-aware evidence | `src/tree_evidence.py` |
| Article structure IR | `src/article_structure_tree.py` |
| Semantic article routing | `src/article_structure_router.py` |
| Research-to-article online bridge | `src/online/article_tree_updater.py` |
| arXiv discovery | `src/online/arxiv_source.py` |
| SQLite state and aliases | `src/online/state_store.py` |
| Delta FAISS | `src/online/incremental_index.py` |
| Online transaction | `src/online/pipeline.py` |
| One-shot scheduled update | `scripts/online/update_once.py` |
| DeepSurvey evaluation | `scripts/evaluation/evaluation_deep.py` |

## Appendix B. Current Reproduction Commands

```powershell
# Activate the isolated environment.
.venv\Scripts\Activate.ps1

# Run the complete test suite.
python -m unittest discover -s tests -v

# Dry-run arXiv discovery without mutating state.
python scripts\online\update_once.py `
  --config configs\online.example.json `
  --dry_run

# Run one online update.
python scripts\online\update_once.py `
  --config configs\online.example.json

# Full-text DeepSurvey evaluation.
python scripts\evaluation\evaluation_deep.py `
  --saving_path new_output\cv_vit_online_article_tree `
  --topic Vision_Transformers_for_Image_Recognition_online_article_v0002_survey `
  --model deepseek-v4-pro `
  --api_url https://api.deepseek.com/chat/completions `
  --max_content_chars 200000
```

## References (placeholders)

- `[CIT-MESS]` MESS paper and implementation.
- `[CIT-ViT]` Vision Transformer.
- `[CIT-FAISS]` FAISS similarity search.
- `[CIT-ARXIV]` arXiv API documentation.
- `[CIT-ONLINE-SURVEY]` Online literature-survey maintenance work.
- `[CIT-TREE-RETRIEVAL]` Tree-structured or hierarchical retrieval work.
