"""Generate and score the three controlled dual-tree systems.

All systems consume the exact same persisted Phase-1 anchor IDs and are scored
with one recorded judge/sampling profile:

1. ``tree0_wrtree0_main0``: the two-old-tree baseline.
2. ``retree1_wrtree0_main0``: frozen EXP4 research tree + old writing tree.
3. ``retree2_wrtree1_main1``: the six-expert research/writing system.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.local_env import configure_local_environment
from src.provider_config import resolve_provider

LOCAL_PATHS = configure_local_environment(PROJECT_ROOT)


VARIANT_SPECS: Dict[str, Dict[str, str]] = {
    "tree0_wrtree0_main0": {
        "label": "Two old trees baseline",
        "research": "tree0",
        "writing": "wrtree0",
        "main": "main0",
    },
    "retree1_wrtree0_main0": {
        "label": "EXP4 research tree + old writing tree",
        "research": "retree1",
        "writing": "wrtree0",
        "main": "main0",
    },
    "retree2_wrtree1_main1": {
        "label": "Six-expert system",
        "research": "retree2",
        "writing": "wrtree1",
        "main": "main1",
    },
}

PRIMARY_COMPARISONS = (
    ("retree1_wrtree0_main0", "tree0_wrtree0_main0"),
    ("retree2_wrtree1_main1", "tree0_wrtree0_main0"),
    ("retree2_wrtree1_main1", "retree1_wrtree0_main0"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument(
        "--output",
        default=str(LOCAL_PATHS.output_dir / "tree_variant_scores"),
        help="Comparison root; every variant receives an isolated subdirectory.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "generate", "evaluate", "summarize", "resume"],
        default="all",
        help=(
            "resume evaluates missing/failed metrics from an existing "
            "generation manifest and then rebuilds the summary."
        ),
    )
    parser.add_argument(
        "--variant",
        action="append",
        choices=list(VARIANT_SPECS),
        default=[],
        help=(
            "Restrict evaluation to one variant. Repeat to select multiple "
            "variants. Generation remains an end-to-end operation."
        ),
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the factorial comparison plan without loading models or calling APIs.",
    )

    # Generation provider and common MESS configuration.
    parser.add_argument("--provider", default="")
    parser.add_argument(
        "--provider_config", default="./configs/providers.local.json"
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--api_url", default="")
    parser.add_argument("--api_key", default="")
    parser.add_argument(
        "--image_api_key", default=os.environ.get("MESS_IMAGE_API_KEY", "")
    )
    parser.add_argument("--db_path", default=str(LOCAL_PATHS.database_dir))
    parser.add_argument(
        "--embedding_model", default="nomic-ai/nomic-embed-text-v1"
    )
    parser.add_argument("--initial_num", type=int, default=30)
    parser.add_argument("--recursive_depth", type=int, default=2)
    parser.add_argument("--retrieval_branch_width", type=int, default=3)
    parser.add_argument("--context_papers", type=int, default=12)
    parser.add_argument("--outline_reference_num", type=int, default=1500)
    parser.add_argument("--subsection_len", type=int, default=700)
    parser.add_argument("--tree_root_num", type=int, default=3)
    parser.add_argument("--tree_max_depth", type=int, default=4)
    parser.add_argument("--tree_branch_width", type=int, default=2)
    parser.add_argument("--tree_node_budget", type=int, default=24)
    parser.add_argument("--tree_candidate_multiplier", type=int, default=3)
    parser.add_argument("--tree_min_relation_score", type=float, default=0.45)
    parser.add_argument("--exp4_gamma", type=float, default=0.20)
    parser.add_argument("--exp4_eta", type=float, default=None)
    parser.add_argument("--exp4_seed", type=int, default=0)

    # Judge profile.  Empty values fall back to the generation profile.
    parser.add_argument("--judge_provider", default="")
    parser.add_argument("--judge_provider_config", default="")
    parser.add_argument("--judge_model", default="")
    parser.add_argument("--judge_api_url", default="")
    parser.add_argument("--judge_api_key", default="")
    parser.add_argument("--judge_temperature", type=float, default=0.0)
    parser.add_argument("--judge_max_tokens", type=int, default=800)
    parser.add_argument("--judge_max_content_chars", type=int, default=10000)
    parser.add_argument("--judge_seed", type=int, default=42)
    parser.add_argument("--vision_model", default="")
    parser.add_argument("--request_sleep", type=float, default=1.0)
    parser.add_argument("--skip_deep", action="store_true")
    parser.add_argument("--skip_lid_sdr", action="store_true")
    parser.add_argument("--skip_citation", action="store_true")
    parser.add_argument(
        "--include_strict_image_metrics",
        action="store_true",
        help="Also call eval_image_metrics.py when a variant contains images.",
    )
    parser.add_argument("--citation_max_claims", type=int, default=0)
    parser.add_argument("--citation_max_precision_checks", type=int, default=0)
    parser.add_argument("--citation_workers", type=int, default=4)
    return parser.parse_args()


def safe_topic(topic: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "_", topic)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def comparison_plan() -> Dict[str, object]:
    return {
        "variants": VARIANT_SPECS,
        "primary_comparisons": [
            {"candidate": candidate, "reference": reference}
            for candidate, reference in PRIMARY_COMPARISONS
        ],
        "fairness": {
            "phase1_anchor_ids_shared_exactly": True,
            "generation_provider_shared": True,
            "generation_budgets_shared": True,
            "judge_profile_shared": True,
            "judge_sampling_profile_shared": True,
            "judge_is_not_used_by_tree_objectives": True,
        },
    }


def _base_config(args: argparse.Namespace, provider, saving_path: Path):
    from main import MESSConfig

    return MESSConfig(
        topic=args.topic,
        saving_path=str(saving_path),
        model_name=provider.model,
        api_url=provider.api_url,
        api_key=provider.api_key,
        image_api_key=args.image_api_key,
        db_path=args.db_path,
        embedding_model=args.embedding_model,
        rag_num=args.context_papers,
        initial_retrieval_num=args.initial_num,
        outline_reference_num=args.outline_reference_num,
        subsection_len=args.subsection_len,
        max_recursive_depth=args.recursive_depth,
        branch_width=args.retrieval_branch_width,
        retrieval_mode="graph",
        tree_max_depth=args.tree_max_depth,
        tree_root_num=args.tree_root_num,
        tree_branch_width=args.tree_branch_width,
        tree_node_budget=args.tree_node_budget,
        tree_candidate_multiplier=args.tree_candidate_multiplier,
        tree_min_relation_score=args.tree_min_relation_score,
        tree_context_papers=args.context_papers,
        exp4_gamma=args.exp4_gamma,
        exp4_eta=args.exp4_eta,
        exp4_seed=args.exp4_seed,
        provider_name=provider.name,
    )


def generate_variants(
    args: argparse.Namespace, root: Path
) -> Dict[str, object]:
    from main import MESSEngine

    provider = resolve_provider(
        provider=args.provider,
        config_path=args.provider_config,
        model_override=args.model,
        api_url_override=args.api_url,
        api_key_override=args.api_key,
    )
    shared_dir = root / "_shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    engine = MESSEngine(_base_config(args, provider, shared_dir))

    # All research variants start from the same Phase-1 anchors.
    frozen_seeds = engine.researcher.phase1_anti_drift_expansion(
        args.topic, args.initial_num
    )
    seed_path = shared_dir / "frozen_phase1_anchor_ids.json"
    write_json(seed_path, frozen_seeds)

    results: Dict[str, Dict[str, object]] = {}

    def run(
        variant: str,
        retrieval_mode: str,
        *,
        frozen_tree_path: str = "",
    ) -> Dict[str, object]:
        variant_dir = root / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        engine.config.saving_path = str(variant_dir)
        engine.config.frozen_tree_path = frozen_tree_path
        result = engine.generate_survey(
            args.topic,
            retrieval_mode=retrieval_mode,
            seed_ids=frozen_seeds,
        )
        result["variant"] = variant
        result["variant_spec"] = VARIANT_SPECS[variant]
        results[variant] = result
        return result

    run(
        "tree0_wrtree0_main0",
        retrieval_mode="tree",
    )
    run(
        "retree1_wrtree0_main0",
        retrieval_mode="new_tree",
    )

    from main1 import generate as generate_main1
    from main1 import parse_args as parse_main1_args

    main1_dir = root / "retree2_wrtree1_main1"
    main1_argv = [
        "--topic", args.topic,
        "--saving_path", str(main1_dir),
        "--provider_config", args.provider_config,
        "--model", provider.model,
        "--api_url", provider.api_url,
        "--api_key", provider.api_key,
        "--image_api_key", args.image_api_key,
        "--db_path", args.db_path,
        "--embedding_model", args.embedding_model,
        "--rag_num", str(args.context_papers),
        "--initial_retrieval_num", str(args.initial_num),
        "--phase1_anchor_ids", str(seed_path),
        "--outline_reference_num", str(args.outline_reference_num),
        "--subsection_len", str(args.subsection_len),
        "--tree_root_num", str(args.tree_root_num),
        "--tree_max_depth", str(args.tree_max_depth),
        "--tree_branch_width", str(args.tree_branch_width),
        "--tree_node_budget", str(args.tree_node_budget),
        "--tree_candidate_multiplier", str(args.tree_candidate_multiplier),
        "--tree_min_relation_score", str(args.tree_min_relation_score),
        "--tree_context_papers", str(args.context_papers),
        "--exp4_gamma", str(args.exp4_gamma),
        "--exp4_seed", str(args.exp4_seed),
    ]
    if args.provider:
        main1_argv.extend(["--provider", args.provider])
    if args.exp4_eta is not None:
        main1_argv.extend(["--exp4_eta", str(args.exp4_eta)])
    main1_result = generate_main1(parse_main1_args(main1_argv))
    if main1_result.get("phase1_anchor_ids") != list(frozen_seeds):
        raise RuntimeError(
            "retree2 did not report the exact frozen Phase-1 anchor sequence."
        )
    main1_result["survey_json"] = main1_result["main1_json"]
    main1_result["survey_markdown"] = main1_result["main1_markdown"]
    main1_result["variant"] = "retree2_wrtree1_main1"
    main1_result["variant_spec"] = VARIANT_SPECS["retree2_wrtree1_main1"]
    results["retree2_wrtree1_main1"] = main1_result

    manifest = {
        "schema_version": "1.0",
        "created_at_unix": time.time(),
        "topic": args.topic,
        "provider": provider.public_dict(),
        "plan": comparison_plan(),
        "shared_inputs": {
            "phase1_anchor_ids": str(seed_path),
            "phase1_anchor_count": len(frozen_seeds),
            "phase1_anchor_digest": __import__("hashlib").sha256(
                json.dumps(frozen_seeds, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
        "variants": results,
    }
    write_json(root / "generation_manifest.json", manifest)
    return manifest


def _redacted_command(command: Sequence[str]) -> List[str]:
    redacted = list(command)
    for index, item in enumerate(redacted[:-1]):
        if item == "--api_key":
            redacted[index + 1] = "***"
    return redacted


def run_command(
    command: Sequence[str],
    log_path: Path,
    judge_api_key: str,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["MESS_JUDGE_API_KEY"] = judge_api_key
    env["MESS_API_KEY"] = judge_api_key
    # The desktop shell may already define HF_HOME elsewhere.  Evaluation
    # subprocesses must use the same verified external cache as generation.
    cache_root = LOCAL_PATHS.cache_dir
    env["HF_HOME"] = str(cache_root / "huggingface")
    env["HF_HUB_CACHE"] = str(cache_root / "huggingface" / "hub")
    env["TRANSFORMERS_CACHE"] = str(
        cache_root / "huggingface" / "transformers"
    )
    env["SENTENCE_TRANSFORMERS_HOME"] = str(
        cache_root / "sentence-transformers"
    )
    env["TORCH_HOME"] = str(cache_root / "torch")
    completed = subprocess.run(
        list(command),
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "COMMAND: "
        + " ".join(_redacted_command(command))
        + "\n\nSTDOUT:\n"
        + completed.stdout
        + "\n\nSTDERR:\n"
        + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Evaluator failed with exit code {completed.returncode}; "
            f"see {log_path}"
        )
    return completed


def _judge_profile(args: argparse.Namespace):
    return resolve_provider(
        provider=args.judge_provider or args.provider,
        config_path=(
            args.judge_provider_config or args.provider_config
        ),
        model_override=args.judge_model,
        api_url_override=args.judge_api_url,
        api_key_override=args.judge_api_key,
    )


def _fresh_eval_input(
    root: Path, variant: str, survey_json: Path
) -> Path:
    input_dir = root / "_evaluation_inputs" / variant
    input_dir.mkdir(parents=True, exist_ok=True)
    # Evaluators must see exactly one survey JSON, not tree artifacts or stale
    # results from an earlier run.
    for existing in input_dir.iterdir():
        if existing.is_file():
            existing.unlink()
        elif existing.is_dir():
            shutil.rmtree(existing)
    # A legitimate old-baseline survey is named ``*_tree.json``.  The
    # standalone citation evaluator reserves that suffix for tree artifacts,
    # so use a neutral name inside this isolated one-file directory.
    shutil.copy2(survey_json, input_dir / "survey.json")
    return input_dir


def _resolve_local_embedding_model(model: str) -> str:
    """Prefer a complete local sentence-transformers snapshot for evaluation."""
    direct = Path(model).expanduser()
    if direct.is_dir():
        return str(direct.resolve())
    cache_model = (
        LOCAL_PATHS.cache_dir
        / "sentence-transformers"
        / ("models--" + model.replace("/", "--"))
    )
    ref = cache_model / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        snapshot = cache_model / "snapshots" / revision
        if (
            (snapshot / "config.json").is_file()
            and (snapshot / "modules.json").is_file()
        ):
            return str(snapshot.resolve())
    return model


def _parse_lid_sdr(output: str) -> Dict[str, Optional[float]]:
    lid_match = re.search(
        r"Logical Idea Density \(LID\):\s*([0-9.]+)%", output
    )
    sdr_match = re.search(
        r"Semantic Drift Rate \(SDR\)\s*:\s*([0-9.]+)%", output
    )
    return {
        "logical_idea_density_percent": (
            float(lid_match.group(1)) if lid_match else None
        ),
        "semantic_drift_rate_percent": (
            float(sdr_match.group(1)) if sdr_match else None
        ),
    }


def _deep_has_failures(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        dimensions = payload.get("textual_evaluation", {})
        for name in (
            "Objective Clarity",
            "Classification-Evolution Coherence",
            "Dataset & Metric Coverage",
            "In-depth Comparison",
            "Critical Analysis",
            "Research Gaps",
            "Future Work",
        ):
            result = dimensions.get(name, {})
            score = int(result.get("score", 0))
            if not 1 <= score <= 5:
                return True
        return False
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return True


def evaluate_variants(
    args: argparse.Namespace,
    root: Path,
    manifest: Mapping[str, object],
) -> Dict[str, object]:
    judge = _judge_profile(args)
    if not judge.api_key:
        raise ValueError(
            "Judge API key is missing; configure --judge_provider or "
            "MESS_JUDGE_API_KEY."
        )
    vision_model = args.vision_model or judge.model
    evaluation_embedding_model = _resolve_local_embedding_model(
        args.embedding_model
    )
    judge_sampling_policy = {
        "temperature": args.judge_temperature,
        "max_tokens": args.judge_max_tokens,
        "max_content_chars": args.judge_max_content_chars,
        "citation_max_claims": args.citation_max_claims,
        "citation_max_precision_checks": args.citation_max_precision_checks,
        "citation_seed": args.judge_seed,
    }
    evaluation_manifest_path = root / "evaluation_manifest.json"
    if evaluation_manifest_path.is_file():
        evaluation_manifest = json.loads(
            evaluation_manifest_path.read_text(encoding="utf-8")
        )
        old_judge = evaluation_manifest.get("judge")
        old_policy = evaluation_manifest.get("judge_sampling_policy")
        if old_judge and old_judge != judge.public_dict():
            raise ValueError(
                "Existing scores use a different judge profile; choose a "
                "fresh --output directory."
            )
        if old_policy and old_policy != judge_sampling_policy:
            raise ValueError(
                "Existing scores use a different judge sampling policy; "
                "choose a fresh --output directory."
            )
    else:
        evaluation_manifest = {"variants": {}}
    evaluation_manifest["judge"] = judge.public_dict()
    evaluation_manifest["vision_model"] = vision_model
    evaluation_manifest["embedding_model"] = {
        "requested": args.embedding_model,
        "resolved_for_evaluation": evaluation_embedding_model,
    }
    evaluation_manifest["judge_sampling_policy"] = judge_sampling_policy
    evaluation_manifest.setdefault("variants", {})

    variants = list(args.variant or VARIANT_SPECS)
    for variant in variants:
        result = dict(manifest["variants"][variant])
        variant_dir = root / variant
        score_dir = variant_dir / "_scores"
        score_dir.mkdir(parents=True, exist_ok=True)
        survey_json = Path(str(result["survey_json"]))
        if not survey_json.exists():
            raise FileNotFoundError(
                f"Generated survey is missing for {variant}: {survey_json}"
            )
        eval_input = _fresh_eval_input(root, variant, survey_json)
        status: Dict[str, object] = {
            "survey_json": str(survey_json),
            "evaluation_input": str(eval_input),
        }
        deep_result = (
            variant_dir
            / f"{survey_json.stem}_{judge.model}_tree_compare_comprehensive_evaluation.json"
        )

        if not args.skip_deep:
            if deep_result.exists() and not _deep_has_failures(deep_result):
                status["deep_evaluation"] = "reused"
            else:
                command = [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/evaluation/evaluation_deep.py"),
                    "--saving_path",
                    str(variant_dir),
                    "--topic",
                    survey_json.stem,
                    "--model",
                    judge.model,
                    "--vision_model",
                    vision_model,
                    "--api_url",
                    judge.api_url,
                    "--api_key",
                    judge.api_key,
                    "--request_sleep",
                    str(args.request_sleep),
                    "--temperature",
                    str(args.judge_temperature),
                    "--max_tokens",
                    str(args.judge_max_tokens),
                    "--max_content_chars",
                    str(args.judge_max_content_chars),
                    "--eval_tag",
                    "tree_compare",
                    "--retry_failed",
                    "--parse_retries",
                    "3",
                ]
                try:
                    run_command(
                        command,
                        score_dir / "deep_evaluation.log",
                        judge.api_key,
                    )
                    if not deep_result.exists():
                        raise RuntimeError(
                            "Deep evaluation returned without producing its JSON result."
                        )
                    status["deep_evaluation"] = "completed"
                except Exception as exc:
                    status["deep_evaluation"] = f"failed: {exc}"

        if not args.skip_lid_sdr:
            cached_lid_sdr = score_dir / "lid_sdr.json"
            if cached_lid_sdr.exists():
                status["lid_sdr"] = "reused"
            else:
                command = [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/evaluation/eval_full_metrics.py"),
                    "--results_dir",
                    str(eval_input),
                    "--db_path",
                    args.db_path,
                    "--embedding_model",
                    evaluation_embedding_model,
                    "--model",
                    judge.model,
                    "--api_url",
                    judge.api_url,
                    "--api_key",
                    judge.api_key,
                    "--temperature",
                    str(args.judge_temperature),
                ]
                try:
                    completed = run_command(
                        command, score_dir / "lid_sdr.log", judge.api_key
                    )
                    lid_sdr = _parse_lid_sdr(completed.stdout)
                    write_json(cached_lid_sdr, lid_sdr)
                    status["lid_sdr"] = "completed"
                except Exception as exc:
                    status["lid_sdr"] = f"failed: {exc}"

        if not args.skip_citation:
            cached_citation = score_dir / "citation_prf_aggregate.json"
            if cached_citation.exists():
                status["citation_prf"] = "reused"
            else:
                command = [
                    sys.executable,
                    str(
                        PROJECT_ROOT
                        / "scripts/evaluation/evaluate_citation_prf_none.py"
                    ),
                    "--saving_path",
                    str(eval_input),
                    "--db_path",
                    args.db_path,
                    "--model",
                    judge.model,
                    "--api_url",
                    judge.api_url,
                    "--api_key",
                    judge.api_key,
                    "--workers",
                    str(args.citation_workers),
                    "--max_claims",
                    str(args.citation_max_claims),
                    "--max_precision_checks",
                    str(args.citation_max_precision_checks),
                    "--temperature",
                    str(args.judge_temperature),
                    "--seed",
                    str(args.judge_seed),
                    "--output_prefix",
                    "citation_prf",
                ]
                try:
                    run_command(
                        command, score_dir / "citation_prf.log", judge.api_key
                    )
                    aggregate_path = (
                        eval_input / "citation_prf_aggregate.json"
                    )
                    if not aggregate_path.exists():
                        raise RuntimeError(
                            "Citation evaluation returned without aggregate metrics."
                        )
                    shutil.copy2(
                        aggregate_path,
                        cached_citation,
                    )
                    status["citation_prf"] = "completed"
                except Exception as exc:
                    status["citation_prf"] = f"failed: {exc}"

        fig_dir = variant_dir / "fig"
        if args.include_strict_image_metrics and fig_dir.exists():
            command = [
                sys.executable,
                str(PROJECT_ROOT / "scripts/evaluation/eval_image_metrics.py"),
                "--image_dir",
                str(fig_dir),
                "--model",
                vision_model,
                "--api_url",
                judge.api_url,
                "--api_key",
                judge.api_key,
            ]
            try:
                run_command(
                    command,
                    score_dir / "strict_image_metrics.log",
                    judge.api_key,
                )
                result_path = fig_dir / "result_serious2.json"
                if result_path.exists():
                    shutil.copy2(
                        result_path,
                        score_dir / "strict_image_metrics.json",
                    )
                status["strict_image_metrics"] = "completed"
            except Exception as exc:
                status["strict_image_metrics"] = f"failed: {exc}"

        write_json(score_dir / "evaluation_status.json", status)
        evaluation_manifest["variants"][variant] = status

    write_json(evaluation_manifest_path, evaluation_manifest)
    return evaluation_manifest


def _latest(paths: Iterable[Path]) -> Optional[Path]:
    existing = [path for path in paths if path.exists()]
    return max(existing, key=lambda path: path.stat().st_mtime) if existing else None


def _mean(values: Iterable[object]) -> Optional[float]:
    valid: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        valid.append(number)
    return sum(valid) / len(valid) if valid else None


def collect_variant_scores(root: Path, variant: str) -> Dict[str, object]:
    variant_dir = root / variant
    score_dir = variant_dir / "_scores"
    metrics: Dict[str, object] = {
        "variant": variant,
        "label": VARIANT_SPECS[variant]["label"],
    }

    deep_path = _latest(
        variant_dir.glob("*_tree_compare_comprehensive_evaluation.json")
    )
    if deep_path:
        deep = json.loads(deep_path.read_text(encoding="utf-8"))
        textual = dict(deep.get("textual_evaluation", {}))
        dimension_scores = {
            dimension: result.get("score")
            for dimension, result in textual.items()
            if isinstance(result, dict)
        }
        metrics["deep_text_dimensions"] = dimension_scores
        metrics["deep_text_average_5"] = _mean(dimension_scores.values())
        visual = dict(deep.get("visual_evaluation", {}))
        visual_values = []
        for image_type in visual.values():
            if not isinstance(image_type, dict):
                continue
            averages = image_type.get("average_scores", {})
            if isinstance(averages, dict):
                visual_values.extend(
                    value for value in averages.values() if value is not None
                )
        metrics["deep_visual_average_5"] = _mean(visual_values)
        metrics["deep_evaluation_file"] = str(deep_path)

    lid_path = score_dir / "lid_sdr.json"
    if lid_path.exists():
        metrics.update(json.loads(lid_path.read_text(encoding="utf-8")))

    citation_path = score_dir / "citation_prf_aggregate.json"
    if citation_path.exists():
        citation = json.loads(citation_path.read_text(encoding="utf-8"))
        for key in (
            "macro_citation_precision",
            "macro_citation_recall",
            "macro_citation_f1",
            "micro_citation_precision",
            "micro_citation_recall",
            "micro_citation_f1",
            "macro_citation_resolution_rate",
            "macro_reference_usage_recall",
        ):
            metrics[key] = citation.get(key)

    strict_image_path = score_dir / "strict_image_metrics.json"
    if strict_image_path.exists():
        strict = json.loads(strict_image_path.read_text(encoding="utf-8"))
        dimensions = ("CSA", "VPC", "VHA", "VID")
        metrics["strict_image_average_5"] = _mean(
            item.get(dimension)
            for item in strict.values()
            if isinstance(item, dict)
            for dimension in dimensions
        )
    return metrics


def _numeric_delta(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
) -> Dict[str, Dict[str, Optional[float]]]:
    keys = (
        "deep_text_average_5",
        "deep_visual_average_5",
        "logical_idea_density_percent",
        "semantic_drift_rate_percent",
        "macro_citation_precision",
        "macro_citation_recall",
        "macro_citation_f1",
        "micro_citation_precision",
        "micro_citation_recall",
        "micro_citation_f1",
        "strict_image_average_5",
    )
    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    for key in keys:
        try:
            candidate_value = float(candidate[key])
            reference_value = float(reference[key])
        except (KeyError, TypeError, ValueError):
            deltas[key] = {"raw_delta": None, "improvement": None}
            continue
        raw_delta = candidate_value - reference_value
        improvement = (
            -raw_delta if key == "semantic_drift_rate_percent" else raw_delta
        )
        deltas[key] = {
            "raw_delta": round(raw_delta, 8),
            "improvement": round(improvement, 8),
        }

    candidate_dimensions = candidate.get("deep_text_dimensions", {})
    reference_dimensions = reference.get("deep_text_dimensions", {})
    if isinstance(candidate_dimensions, dict) and isinstance(
        reference_dimensions, dict
    ):
        dimension_delta = {}
        for dimension in sorted(
            set(candidate_dimensions) | set(reference_dimensions)
        ):
            try:
                dimension_delta[dimension] = round(
                    float(candidate_dimensions[dimension])
                    - float(reference_dimensions[dimension]),
                    8,
                )
            except (KeyError, TypeError, ValueError):
                dimension_delta[dimension] = None
        deltas["deep_text_dimensions"] = dimension_delta
    return deltas


def _format_metric(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def summarize_scores(root: Path) -> Dict[str, object]:
    records = {
        variant: collect_variant_scores(root, variant)
        for variant in VARIANT_SPECS
    }
    comparisons = []
    for candidate, reference in PRIMARY_COMPARISONS:
        comparisons.append(
            {
                "candidate": candidate,
                "reference": reference,
                "deltas": _numeric_delta(
                    records[candidate], records[reference]
                ),
            }
        )
    baseline = "tree0_wrtree0_main0"
    versus_baseline = {
        variant: _numeric_delta(record, records[baseline])
        for variant, record in records.items()
        if variant != baseline
    }
    summary = {
        "schema_version": "1.0",
        "metric_policy": {
            "primary_score": "mean of seven DeepSurvey textual dimensions",
            "composite_cross_metric_score": None,
            "reason": (
                "DeepSurvey, citation, LID, SDR, and visual metrics use "
                "different scales and are reported separately."
            ),
            "higher_is_better_except": ["semantic_drift_rate_percent"],
        },
        "records": records,
        "primary_comparisons": comparisons,
        "versus_tree0_wrtree0_main0": versus_baseline,
    }
    write_json(root / "comparison_scores.json", summary)

    csv_fields = [
        "variant",
        "label",
        "deep_text_average_5",
        "deep_visual_average_5",
        "logical_idea_density_percent",
        "semantic_drift_rate_percent",
        "macro_citation_precision",
        "macro_citation_recall",
        "macro_citation_f1",
        "micro_citation_f1",
        "strict_image_average_5",
    ]
    with (root / "comparison_scores.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for variant in VARIANT_SPECS:
            writer.writerow(
                {key: records[variant].get(key, "") for key in csv_fields}
            )

    lines = [
        f"# Tree-variant score comparison",
        "",
        "No cross-scale composite score is used.",
        "",
        "| Variant | Deep text /5 | LID % | SDR % ↓ | Citation F1 | Visual /5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANT_SPECS:
        record = records[variant]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(record["label"]),
                    _format_metric(record.get("deep_text_average_5")),
                    _format_metric(
                        record.get("logical_idea_density_percent"), 1
                    ),
                    _format_metric(
                        record.get("semantic_drift_rate_percent"), 1
                    ),
                    _format_metric(record.get("macro_citation_f1")),
                    _format_metric(record.get("deep_visual_average_5")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Required comparisons", ""])
    for comparison in comparisons:
        primary = comparison["deltas"]["deep_text_average_5"]["improvement"]
        lines.append(
            f"- `{comparison['candidate']}` vs `{comparison['reference']}`: "
            f"Deep-text improvement = {_format_metric(primary)}."
        )
    (root / "comparison_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return summary


def load_generation_manifest(root: Path) -> Dict[str, object]:
    path = root / "generation_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Generation manifest not found: {path}. Run --stage generate first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    root = Path(args.output).resolve()
    if args.dry_run:
        print(json.dumps(comparison_plan(), indent=2, ensure_ascii=False))
        return
    root.mkdir(parents=True, exist_ok=True)

    manifest: Optional[Dict[str, object]] = None
    if args.stage in {"all", "generate"}:
        manifest = generate_variants(args, root)
    if args.stage in {"all", "evaluate", "resume"}:
        manifest = manifest or load_generation_manifest(root)
        evaluate_variants(args, root, manifest)
    if args.stage in {"all", "summarize", "resume"}:
        summarize_scores(root)

    print(
        json.dumps(
            {
                "output": str(root),
                "stage": args.stage,
                "comparison_scores": str(root / "comparison_scores.json"),
                "comparison_report": str(root / "comparison_report.md"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
