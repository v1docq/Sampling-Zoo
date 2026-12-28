from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
BENCHMARK_DIR = Path(__file__).resolve().parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from rmt_regression_big_datasets import (  # noqa: E402
    DEFAULT_BUDGET_APPLICATION as BIG_BUDGET_APPLICATION,
    DEFAULT_BUDGET_RATIOS as BIG_BUDGETS,
    DEFAULT_CLUSTER_ENSEMBLE_METHOD as BIG_CLUSTER_ENSEMBLE_METHOD,
    DEFAULT_ENSEMBLE_METHODS as BIG_ENSEMBLES,
    DEFAULT_RMT_REGRESSION_TASKS as BIG_TASKS,
    DEFAULT_ROUTER_MODES as BIG_ROUTERS,
    DEFAULT_STRATEGIES as BIG_STRATEGIES,
    make_rmt_experiment_strategy_configs as make_big_strategy_configs,
)
from rmt_regression_medium_datasets import (  # noqa: E402
    DEFAULT_BUDGET_RATIOS as MEDIUM_BUDGETS,
    DEFAULT_ENSEMBLE_METHODS as MEDIUM_ENSEMBLES,
    DEFAULT_RMT_REGRESSION_TASKS as MEDIUM_TASKS,
    DEFAULT_ROUTER_MODES as MEDIUM_ROUTERS,
    DEFAULT_STRATEGIES as MEDIUM_STRATEGIES,
    RMTRegressionExperimentConfig as MediumConfig,
    RMTRegressionExperimentOrchestrator as MediumOrchestrator,
)
from sampling_zoo.core.experiment.contracts import StrategyGridContract  # noqa: E402
from sampling_zoo.core.experiment.morphisms import normalize_strategy_grid  # noqa: E402


DEFAULT_SEEDS = (42, 123, 2026)
ROUTING_PROFILES: dict[str, dict[str, Any]] = {
    "default": {},
    "temperature_4": {"routing_temperature": 4.0},
    "sampled_centroid": {"routing_representation": "sampled_centroid"},
    "medoid": {"routing_representation": "medoid"},
    "median_scaled": {"routing_metric": "median_scaled_euclidean"},
    "cosine": {"routing_metric": "cosine"},
    "diag_mahalanobis": {"routing_metric": "diag_shrinkage_mahalanobis"},
    "full_mahalanobis": {"routing_metric": "full_shrinkage_mahalanobis"},
    "gmm_diag": {
        "routing_metric": "diag_shrinkage_mahalanobis",
        "routing_kernel": "gmm_posterior",
    },
}


@dataclass(frozen=True)
class BigValidationConfig(MediumConfig):
    """Big scientific grid with the medium runner's strict resume contract."""

    full_dataset_budget_ratio: float = 1.0
    budget_application: str = BIG_BUDGET_APPLICATION
    cluster_ensemble_method: str = BIG_CLUSTER_ENSEMBLE_METHOD
    cluster_algorithms: Sequence[str] | None = None
    include_full_dataset: bool = True
    routing_settings: Sequence[tuple[float, float]] | None = None
    routing_profiles: Sequence[str] | None = None
    validation_pruning_modes: Sequence[bool] | None = None
    pruning_min_relative_improvements: Sequence[float] | None = None
    target_contrast_weights: Sequence[float] | None = None


class BigValidationOrchestrator(MediumOrchestrator):
    def _run_id_prefix(self) -> str:
        return "run_rmt_validation_big"

    def _build_strategy_grid(self) -> StrategyGridContract:
        configs = make_big_strategy_configs(
            problem_type="regression",
            strategies=self.config.strategies,
            ensemble_methods=self.config.ensemble_methods,
            budget_ratios=self.config.budget_ratios,
            full_dataset_budget_ratio=self.config.full_dataset_budget_ratio,
            budget_application=self.config.budget_application,
            cluster_ensemble_method=self.config.cluster_ensemble_method,
            view_strategies=self.config.view_strategies,
            n_partitions=self.config.n_partitions,
            seed=self.config.seed,
            show_progress=self.config.show_progress,
            router_modes=self.config.router_modes,
        )
        if self.config.cluster_algorithms:
            selected_algorithms = list(self.config.cluster_algorithms)
            for strategy_config in configs.values():
                if strategy_config.get("strategy") in {
                    "rmt_contraction",
                    "raw_feature_clustering",
                }:
                    strategy_config["cluster_algorithms"] = selected_algorithms
        if not self.config.include_full_dataset:
            configs = {
                name: value
                for name, value in configs.items()
                if not name.startswith("full_dataset")
            }
        configs = _expand_rmt_improvement_grid(
            configs,
            routing_settings=self.config.routing_settings,
            routing_profiles=self.config.routing_profiles,
            validation_pruning_modes=self.config.validation_pruning_modes,
            pruning_min_relative_improvements=(
                self.config.pruning_min_relative_improvements
            ),
            target_contrast_weights=self.config.target_contrast_weights,
        )
        return normalize_strategy_grid(configs)


def _float_tag(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def _expand_rmt_improvement_grid(
    configs: Mapping[str, Mapping[str, Any]],
    *,
    routing_settings: Sequence[tuple[float, float]] | None,
    routing_profiles: Sequence[str] | None,
    validation_pruning_modes: Sequence[bool] | None,
    pruning_min_relative_improvements: Sequence[float] | None,
    target_contrast_weights: Sequence[float] | None,
) -> dict[str, dict[str, Any]]:
    """Expand only aggregation-time RMT ablations.

    The options are deliberately opt-in, so the camera-ready protocol and all
    existing commands retain their previous grids.  Every expanded variant
    uses the same partitions and expert models; only pruning or routing is
    changed and evaluated on the independent selection-validation split.
    """
    source_configs: dict[str, dict[str, Any]] = {}
    for name, raw_config in configs.items():
        config = dict(raw_config)
        if (
            str(config.get("strategy", "")) == "rmt_contraction"
            and target_contrast_weights
        ):
            for weight in target_contrast_weights:
                if not np.isfinite(weight) or weight < 0:
                    raise ValueError(
                        "target contrast weight must be finite and non-negative"
                    )
                variant = dict(config)
                variant["target_contrast_weight"] = float(weight)
                source_configs[
                    f"{name}__target_contrast_{_float_tag(float(weight))}"
                ] = variant
        else:
            source_configs[name] = config

    expanded: dict[str, dict[str, Any]] = {}
    for name, config in source_configs.items():
        ensemble_method = str(config.get("ensemble_method", ""))
        strategy = str(config.get("strategy", ""))
        router = str(config.get("router", "spectral"))

        if (
            ensemble_method == "voting"
            and (validation_pruning_modes or pruning_min_relative_improvements)
        ):
            modes = validation_pruning_modes or (True,)
            thresholds = pruning_min_relative_improvements or (0.0,)
            for enabled in modes:
                if not enabled:
                    variant = dict(config)
                    variant["validation_pruning"] = False
                    expanded[f"{name}__pruning_off"] = variant
                    continue
                for threshold in thresholds:
                    if not np.isfinite(threshold) or threshold < 0:
                        raise ValueError(
                            "pruning minimum relative improvement must be "
                            "finite and non-negative"
                        )
                    variant = dict(config)
                    variant["validation_pruning"] = True
                    variant[
                        "validation_pruning_min_relative_improvement"
                    ] = float(threshold)
                    suffix = _float_tag(float(threshold))
                    expanded[
                        f"{name}__pruning_on__min_relative_{suffix}"
                    ] = variant
            continue

        if (
            strategy == "rmt_contraction"
            and ensemble_method == "routed_weighted"
            and router == "spectral"
            and (routing_settings or routing_profiles)
        ):
            variants: list[tuple[str, dict[str, Any]]] = []
            for profile_name in routing_profiles or ():
                if profile_name not in ROUTING_PROFILES:
                    raise ValueError(f"Unknown routing profile: {profile_name}")
                variants.append(
                    (f"__profile_{profile_name}", ROUTING_PROFILES[profile_name])
                )
            for temperature, shrinkage in routing_settings or ():
                if temperature <= 0:
                    raise ValueError("routing temperature must be positive")
                if not 0 <= shrinkage <= 1:
                    raise ValueError("routing shrinkage must be in [0, 1]")
                variants.append(
                    (
                        f"__temperature_{_float_tag(temperature)}"
                        f"__shrinkage_{_float_tag(shrinkage)}",
                        {
                            "routing_temperature": float(temperature),
                            "routing_shrinkage": float(shrinkage),
                        },
                    )
                )
            for suffix, overrides in variants:
                variant = dict(config)
                variant.update(overrides)
                expanded[f"{name}{suffix}"] = variant
            continue

        expanded[name] = config
    return expanded


def _failed_metric_files(seed_dir: Path) -> tuple[Path, ...]:
    """Return persisted leaf runs that must be retried.

    A benchmark worker deliberately records leaf-level exceptions instead of
    aborting the whole grid.  Consequently, a worker can exit with code zero
    and write ``status=completed`` even when one or more configurations failed.
    The resume contract already knows how to retry such records; the multiseed
    parent only needs to avoid skipping the seed prematurely.
    """
    failed: list[Path] = []
    metrics_dir = seed_dir / "metrics"
    if not metrics_dir.exists():
        return ()
    for path in sorted(metrics_dir.glob("*split*.json")):
        if path.name == "ensemble_runs.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            failed.append(path)
            continue
        extra = payload.get("extra", {}) if isinstance(payload, Mapping) else {}
        metrics = payload.get("model_metrics", {}) if isinstance(payload, Mapping) else {}
        if (
            not isinstance(metrics, Mapping)
            or not metrics
            or (isinstance(extra, Mapping) and (extra.get("error") or extra.get("error_code")))
            or str(payload.get("status", "")).lower() == "failed"
        ):
            failed.append(path)
    return tuple(failed)


def _seed_is_successfully_completed(seed_dir: Path) -> bool:
    run_meta = seed_dir / "run_meta.json"
    if not run_meta.exists():
        return False
    try:
        metadata = json.loads(run_meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        metadata.get("status") == "completed"
        and int(metadata.get("records", 0) or 0) > 0
        and not _failed_metric_files(seed_dir)
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the unchanged RMT regression grid on independent pruning/"
            "selection validation splits across multiple global seeds."
        )
    )
    parser.add_argument("--scale", choices=("medium", "big"), default="medium")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--budget", action="append", type=float, dest="budgets")
    parser.add_argument("--strategy", action="append", dest="strategies")
    parser.add_argument(
        "--ensemble-method",
        action="append",
        dest="ensemble_methods",
    )
    parser.add_argument("--router-mode", action="append", dest="router_modes")
    parser.add_argument(
        "--routing-setting",
        action="append",
        dest="routing_settings",
        metavar="TEMPERATURE:SHRINKAGE",
        help=(
            "Repeatable spectral-routing ablation, for example 2:0.05. "
            "Big scale only."
        ),
    )
    parser.add_argument(
        "--validation-pruning",
        action="append",
        choices=("on", "off"),
        dest="validation_pruning_modes",
        help=(
            "Repeat to compare voting with and without pruning. Big scale "
            "only; configurations are selected by independent validation."
        ),
    )
    parser.add_argument(
        "--pruning-min-relative-improvement",
        action="append",
        type=float,
        dest="pruning_min_relative_improvements",
        help=(
            "Repeatable conservative pruning threshold expressed as a "
            "fraction, for example 0.005 for 0.5%%. Big scale only."
        ),
    )
    parser.add_argument(
        "--target-contrast-weight",
        action="append",
        type=float,
        dest="target_contrast_weights",
        help=(
            "Repeatable train-target contrast bonus used only while choosing "
            "an RMT clustering candidate. Big scale only."
        ),
    )
    parser.add_argument(
        "--routing-profile",
        action="append",
        choices=tuple(ROUTING_PROFILES),
        dest="routing_profiles",
        help="Repeatable named spectral-routing geometry ablation.",
    )
    parser.add_argument(
        "--cluster-algorithm",
        action="append",
        dest="cluster_algorithms",
        choices=("kmeans", "bisecting_kmeans", "gmm", "hdbscan"),
        help=(
            "Override the RMT/raw cluster candidate algorithms. Repeat the "
            "option to keep multiple algorithms. Big scale only."
        ),
    )
    parser.add_argument("--max-train-rows", type=int, default=300_000)
    parser.add_argument("--n-partitions", type=int, default=5)
    parser.add_argument(
        "--direct-only",
        action="store_true",
        help=(
            "Run only the single-context direct reference. Big scale only; "
            "use --full-dataset-budget to set its row-budget fraction."
        ),
    )
    parser.add_argument(
        "--full-dataset-budget",
        type=float,
        default=1.0,
        help=(
            "Row-budget fraction for the big-scale direct reference. "
            "Defaults to 1.0."
        ),
    )
    parser.add_argument(
        "--skip-full-baseline",
        action="store_true",
        help="Omit the direct full-dataset baseline for memory-limited big-data runs.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disk-cache-dir", type=Path)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--stratify-regression-validation",
        action="store_true",
        help=(
            "Balance regression target quantiles between pruning and "
            "selection validation sets."
        ),
    )
    parser.add_argument("--worker-seed", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def _defaults(scale: str) -> tuple[Sequence[str], Sequence[float], Sequence[str], Sequence[str], Sequence[str]]:
    if scale == "big":
        return BIG_TASKS, BIG_BUDGETS, BIG_STRATEGIES, BIG_ENSEMBLES, BIG_ROUTERS
    return MEDIUM_TASKS, MEDIUM_BUDGETS, MEDIUM_STRATEGIES, MEDIUM_ENSEMBLES, MEDIUM_ROUTERS


def _parse_routing_settings(values: Sequence[str] | None) -> tuple[tuple[float, float], ...] | None:
    if not values:
        return None
    parsed: list[tuple[float, float]] = []
    for value in values:
        try:
            temperature_text, shrinkage_text = value.split(":", maxsplit=1)
            parsed.append((float(temperature_text), float(shrinkage_text)))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid --routing-setting {value!r}; expected TEMPERATURE:SHRINKAGE"
            ) from error
    return tuple(parsed)


def _worker(args: argparse.Namespace, seed: int) -> Path:
    tasks, budgets, strategies, ensembles, routers = _defaults(args.scale)
    output_dir = args.output_dir.resolve() / f"seed_{seed}"
    selected_tasks = tuple(args.tasks or tasks)
    selected_budgets = () if args.direct_only else tuple(args.budgets or budgets)
    selected_strategies = () if args.direct_only else tuple(args.strategies or strategies)
    selected_ensembles = () if args.direct_only else tuple(args.ensemble_methods or ensembles)
    selected_routers = () if args.direct_only else tuple(args.router_modes or routers)
    selected_models = tuple(args.models or ("tabpfn", "tabicl"))

    resume_from = None
    if output_dir.exists() and any(output_dir.iterdir()):
        resume_from = output_dir

    if args.scale == "big":
        routing_settings = _parse_routing_settings(args.routing_settings)
        pruning_modes = (
            tuple(value == "on" for value in args.validation_pruning_modes)
            if args.validation_pruning_modes
            else None
        )
        config = BigValidationConfig(
            regression_tasks=selected_tasks,
            strategies=selected_strategies,
            models=selected_models,
            ensemble_methods=selected_ensembles,
            budget_ratios=selected_budgets,
            router_modes=selected_routers,
            n_partitions=args.n_partitions,
            max_train_rows=args.max_train_rows,
            seed=seed,
            show_progress=not args.no_progress,
            output_dir=str(output_dir),
            resume_from=resume_from,
            cluster_algorithms=(
                tuple(args.cluster_algorithms)
                if args.cluster_algorithms
                else None
            ),
            include_full_dataset=not args.skip_full_baseline,
            full_dataset_budget_ratio=args.full_dataset_budget,
            routing_settings=routing_settings,
            routing_profiles=(
                tuple(args.routing_profiles) if args.routing_profiles else None
            ),
            validation_pruning_modes=pruning_modes,
            pruning_min_relative_improvements=(
                tuple(args.pruning_min_relative_improvements)
                if args.pruning_min_relative_improvements
                else None
            ),
            target_contrast_weights=(
                tuple(args.target_contrast_weights)
                if args.target_contrast_weights
                else None
            ),
        )
        return BigValidationOrchestrator(config).run()

    config = MediumConfig(
        regression_tasks=selected_tasks,
        strategies=selected_strategies,
        models=selected_models,
        ensemble_methods=selected_ensembles,
        budget_ratios=selected_budgets,
        router_modes=selected_routers,
        n_partitions=args.n_partitions,
        max_train_rows=args.max_train_rows,
        seed=seed,
        show_progress=not args.no_progress,
        output_dir=str(output_dir),
        resume_from=resume_from,
        include_full_dataset=not args.skip_full_baseline,
    )
    return MediumOrchestrator(config).run()


def _parent(args: argparse.Namespace) -> Path:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.disk_cache_dir or (output_dir / "cache")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(args.seeds or DEFAULT_SEEDS)
    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        if _seed_is_successfully_completed(seed_dir):
            print(f"[multiseed] seed={seed} already completed; skip", flush=True)
            continue
        failed_before = _failed_metric_files(seed_dir)
        if failed_before:
            print(
                f"[multiseed] seed={seed} has {len(failed_before)} failed "
                "leaf run(s); resume with retry_failed",
                flush=True,
            )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--scale",
            args.scale,
            "--output-dir",
            str(output_dir),
            "--disk-cache-dir",
            str(cache_dir),
            "--max-train-rows",
            str(args.max_train_rows),
            "--n-partitions",
            str(args.n_partitions),
            "--worker-seed",
            str(seed),
        ]
        for option, values in (
            ("--task", args.tasks),
            ("--model", args.models),
            ("--budget", args.budgets),
            ("--strategy", args.strategies),
            ("--ensemble-method", args.ensemble_methods),
            ("--router-mode", args.router_modes),
            ("--cluster-algorithm", args.cluster_algorithms),
            ("--routing-setting", args.routing_settings),
            ("--routing-profile", args.routing_profiles),
            ("--validation-pruning", args.validation_pruning_modes),
            (
                "--pruning-min-relative-improvement",
                args.pruning_min_relative_improvements,
            ),
            ("--target-contrast-weight", args.target_contrast_weights),
        ):
            for value in values or ():
                command.extend((option, str(value)))
        if args.no_progress:
            command.append("--no-progress")
        if args.skip_full_baseline:
            command.append("--skip-full-baseline")
        if args.direct_only:
            command.append("--direct-only")
        command.extend(("--full-dataset-budget", str(args.full_dataset_budget)))
        if args.stratify_regression_validation:
            command.append("--stratify-regression-validation")
        environment = os.environ.copy()
        environment["SAMPLING_ZOO_DISK_CACHE_DIR"] = str(cache_dir)
        environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "40")
        environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "1024")
        if args.scale == "big":
            environment.setdefault("SAMPLING_ZOO_REPORT_REBUILD_EVERY", "10")
            environment.setdefault("SAMPLING_ZOO_WRITE_LEGACY_ENSEMBLE_JSON", "0")
            environment.setdefault("SAMPLING_ZOO_TRAINED_PARTITION_CACHE_SIZE", "1")
            environment.setdefault(
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True",
            )
        print(f"[multiseed] start seed={seed}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT_DIR, env=environment, check=True)
        failed_after = _failed_metric_files(seed_dir)
        if failed_after:
            examples = ", ".join(path.name for path in failed_after[:3])
            raise RuntimeError(
                f"seed={seed} finished with {len(failed_after)} failed leaf "
                f"run(s): {examples}"
            )
        build_multiseed_report(output_dir)
    build_multiseed_report(output_dir)
    return output_dir


def _metric_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.glob("seed_*/metrics/*split*.json")):
        if path.name == "ensemble_runs.json":
            continue
        yield path


def build_multiseed_report(root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for path in _metric_files(root):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping) or not payload.get("model_metrics"):
            continue
        params = payload.get("strategy_params", {}) or {}
        extra = payload.get("extra", {}) or {}
        selection = extra.get("selection_validation_metrics", {}) or {}
        resources = extra.get("resource_diagnostics", {}) or {}
        timings = payload.get("timings_sec", {}) or {}
        rows.append(
            {
                "dataset": payload.get("dataset"),
                "seed": extra.get("seed", params.get("random_state")),
                "model": params.get("model", extra.get("model")),
                "family": params.get("strategy", extra.get("strategy")),
                "strategy_name": payload.get("strategy"),
                "budget_ratio": params.get("budget_ratio"),
                "ensemble_method": params.get("ensemble_method"),
                "router": params.get("router", "none"),
                "view_strategy": params.get("view_strategy", "none"),
                "validation_pruning": params.get("validation_pruning", True),
                "pruning_min_relative_improvement": params.get(
                    "validation_pruning_min_relative_improvement", 0.0
                ),
                "target_contrast_weight": params.get(
                    "target_contrast_weight", 0.0
                ),
                "routing_temperature": params.get("routing_temperature", 1.0),
                "routing_shrinkage": params.get("routing_shrinkage", 0.05),
                "routing_representation": params.get(
                    "routing_representation", "source_centroid"
                ),
                "routing_metric": params.get(
                    "routing_metric", "squared_euclidean"
                ),
                "routing_kernel": params.get("routing_kernel", "softmax"),
                "selection_validation_rmse": selection.get("rmse"),
                "test_rmse": (payload.get("model_metrics") or {}).get("rmse"),
                "fit_sec": timings.get("fit"),
                "selection_inference_sec": timings.get(
                    "selection_validation_inference"
                ),
                "test_inference_sec": timings.get("inference"),
                "n_train": extra.get("n_train"),
                "n_pruning_val": extra.get("n_pruning_val"),
                "n_selection_val": extra.get("n_selection_val"),
                "n_test": extra.get("n_test"),
                "process_max_rss_bytes": resources.get("process_max_rss_bytes"),
                "cuda_peak_allocated_bytes": resources.get(
                    "cuda_peak_allocated_bytes"
                ),
                "cuda_peak_reserved_bytes": resources.get(
                    "cuda_peak_reserved_bytes"
                ),
                "source_file": str(path.relative_to(root)),
            }
        )
    frame = pd.DataFrame(rows)
    report_dir = root / "multiseed_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(report_dir / "all_runs.csv", index=False)
    if frame.empty:
        return
    keys = [
        "dataset",
        "model",
        "family",
        "budget_ratio",
        "ensemble_method",
        "router",
        "view_strategy",
        "validation_pruning",
        "pruning_min_relative_improvement",
        "target_contrast_weight",
        "routing_temperature",
        "routing_shrinkage",
        "routing_representation",
        "routing_metric",
        "routing_kernel",
    ]
    numeric = [
        "selection_validation_rmse",
        "test_rmse",
        "fit_sec",
        "selection_inference_sec",
        "test_inference_sec",
        "process_max_rss_bytes",
        "cuda_peak_allocated_bytes",
        "cuda_peak_reserved_bytes",
    ]
    grouped = frame.groupby(keys, dropna=False)
    summary = grouped[numeric].agg(["mean", "std", "count"]).reset_index()
    summary.columns = [
        column if isinstance(column, str) else "_".join(item for item in column if item)
        for column in summary.columns
    ]
    for metric in ("selection_validation_rmse", "test_rmse"):
        count = summary[f"{metric}_count"].astype(float)
        std = summary[f"{metric}_std"].astype(float)
        critical = count.map(
            lambda n: float(student_t.ppf(0.975, n - 1)) if n > 1 else np.nan
        )
        half_width = critical * std / np.sqrt(count)
        summary[f"{metric}_ci95_low"] = summary[f"{metric}_mean"] - half_width
        summary[f"{metric}_ci95_high"] = summary[f"{metric}_mean"] + half_width
    summary.to_csv(report_dir / "configuration_summary.csv", index=False)

    eligible = summary.dropna(subset=["selection_validation_rmse_mean"]).copy()
    selected_rows = []
    for (_dataset, _model, _family), group in eligible.groupby(
        ["dataset", "model", "family"], dropna=False
    ):
        selected_rows.append(
            group.sort_values(
                ["selection_validation_rmse_mean", "fit_sec_mean"],
                kind="stable",
            ).iloc[0]
        )
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(
        report_dir / "validation_selected_by_family.csv",
        index=False,
    )


def main() -> Path:
    args = _parse_args()
    if not 0 < args.full_dataset_budget <= 1:
        raise ValueError("--full-dataset-budget must be in (0, 1]")
    if args.direct_only and args.scale != "big":
        raise ValueError("--direct-only is currently supported only for --scale big")
    if args.direct_only and args.skip_full_baseline:
        raise ValueError("--direct-only cannot be combined with --skip-full-baseline")
    if args.scale != "big" and args.full_dataset_budget != 1.0:
        raise ValueError("--full-dataset-budget is currently supported only for --scale big")
    if args.worker_seed is not None:
        os.environ["SAMPLING_ZOO_DISK_CACHE_DIR"] = str(
            (args.disk_cache_dir or (args.output_dir / "cache")).resolve()
        )
        return _worker(args, args.worker_seed)
    return _parent(args)


if __name__ == "__main__":
    print(main())
