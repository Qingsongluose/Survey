# Six-expert three-group reproduction

This branch adds the controlled comparison requested for the dual-tree survey
pipeline. Existing main/EXP4 implementations remain available as controls.

## Systems

| Group | Research tree | Writing tree | Entry point |
|---|---|---|---|
| `tree0_wrtree0_main0` | `tree0` (legacy) | `wrtree0` (legacy) | `main0.py` |
| `retree1_wrtree0_main0` | `retree1` (frozen EXP4 frontier tree) | `wrtree0` | `main0.py` |
| `retree2_wrtree1_main1` | `retree2` (R1/R2) | `wrtree1` (W1/W2/G1/G2) | `main1.py` |

The formal runner creates one Phase-1 anchor list and passes the exact same
ordered paper IDs to all three systems. It records the anchor file and SHA-256
digest in `generation_manifest.json`.

## Environment

Install the dependencies from `requirements.txt` and configure a provider with
`configs/providers.example.json`. Keep real API keys in environment variables
or a gitignored `.env.local`; never commit them.

The default local data layout is:

```text
D:\MESS_data\database\
    arxivid_to_index_abs.json
    arxiv_paper_db.json
    faiss_paper_abs_embeddings.bin
    faiss_paper_title_embeddings.bin
D:\MESS_data\cache\
D:\MESS_data\output\
```

The paths can instead be set through `MESS_DATA_ROOT`, `MESS_DB_PATH`,
`MESS_CACHE_DIR`, and `MESS_OUTPUT_DIR`.

## Validate without API calls

```powershell
.\.venv\python.exe -m unittest tests.test_score_tree_variants tests.test_six_expert_system -v
.\.venv\python.exe main1.py --dry-run
.\.venv\python.exe scripts\experiments\score_tree_variants.py --topic "robust image classification" --dry_run
```

## Run the controlled generation and evaluation

Use a fresh output directory for a formal run:

```powershell
.\.venv\python.exe scripts\experiments\score_tree_variants.py `
  --topic "robust image classification" `
  --output D:\MESS_data\output\three_group_formal `
  --stage all `
  --judge_temperature 0 `
  --judge_max_tokens 800 `
  --judge_max_content_chars 10000 `
  --judge_seed 42 `
  --citation_max_claims 0 `
  --citation_max_precision_checks 0
```

The runner applies the same judge model and sampling policy to all systems and
reports Deep textual scores, LID/SDR, and citation precision/recall/F1.

If an evaluator is interrupted or an API response cannot be parsed, resume
without regenerating surveys:

```powershell
.\.venv\python.exe scripts\experiments\score_tree_variants.py `
  --topic "robust image classification" `
  --output D:\MESS_data\output\three_group_formal `
  --stage resume `
  --judge_temperature 0 `
  --judge_max_tokens 800 `
  --judge_max_content_chars 10000 `
  --judge_seed 42 `
  --citation_max_claims 0 `
  --citation_max_precision_checks 0
```

Final tables are written to `comparison_scores.json`,
`comparison_scores.csv`, and `comparison_report.md` under the output root.

One topic and one run are a case study, not evidence of statistical
significance. Multi-topic or repeated experiments are required for general
claims.
