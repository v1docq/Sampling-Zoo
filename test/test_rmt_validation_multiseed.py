from __future__ import annotations

import json
import sys
from pathlib import Path


BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "examples" / "benchmark"
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from rmt_validation_multiseed import (  # noqa: E402
    BigValidationConfig,
    BigValidationOrchestrator,
    _failed_metric_files,
    _seed_is_successfully_completed,
)


def test_big_validation_grid_can_override_cluster_algorithms() -> None:
    config = BigValidationConfig(
        regression_tasks=("black_friday",),
        strategies=("rmt_contraction",),
        models=("lightgbm",),
        ensemble_methods=("voting",),
        budget_ratios=(0.01,),
        router_modes=("spectral",),
        cluster_algorithms=("kmeans", "bisecting_kmeans", "gmm"),
        include_full_dataset=False,
        show_progress=False,
    )

    grid = BigValidationOrchestrator(config)._build_strategy_grid()

    assert len(grid.strategies) == 1
    assert grid.strategies[0].config["cluster_algorithms"] == [
        "kmeans",
        "bisecting_kmeans",
        "gmm",
    ]


def test_big_validation_grid_expands_conservative_pruning_thresholds() -> None:
    config = BigValidationConfig(
        regression_tasks=("black_friday",),
        strategies=("rmt_contraction",),
        models=("lightgbm",),
        ensemble_methods=("voting",),
        budget_ratios=(0.1,),
        router_modes=("spectral",),
        include_full_dataset=False,
        validation_pruning_modes=(True, False),
        pruning_min_relative_improvements=(0.0, 0.005),
        show_progress=False,
    )

    grid = BigValidationOrchestrator(config)._build_strategy_grid()
    configs = [strategy.config for strategy in grid.strategies]

    assert len(configs) == 3
    assert {
        config.get("validation_pruning_min_relative_improvement")
        for config in configs
        if config.get("validation_pruning", True)
    } == {0.0, 0.005}
    assert sum(not config.get("validation_pruning", True) for config in configs) == 1


def test_big_validation_grid_expands_target_contrast_weights() -> None:
    config = BigValidationConfig(
        regression_tasks=("black_friday",),
        strategies=("rmt_contraction",),
        models=("lightgbm",),
        ensemble_methods=("routed_weighted",),
        budget_ratios=(0.1,),
        router_modes=("spectral",),
        include_full_dataset=False,
        target_contrast_weights=(0.0, 0.25),
        show_progress=False,
    )

    grid = BigValidationOrchestrator(config)._build_strategy_grid()

    assert len(grid.strategies) == 2
    assert {
        strategy.config["target_contrast_weight"]
        for strategy in grid.strategies
    } == {0.0, 0.25}


def test_completed_seed_with_failed_leaf_is_not_skipped(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_42"
    metrics_dir = seed_dir / "metrics"
    metrics_dir.mkdir(parents=True)
    (seed_dir / "run_meta.json").write_text(
        json.dumps({"status": "completed", "records": 1}),
        encoding="utf-8",
    )
    failed_path = metrics_dir / "dataset__strategy__split_1.json"
    failed_path.write_text(
        json.dumps(
            {
                "model_metrics": {},
                "extra": {"error": "CUDA out of memory", "error_code": "OutOfMemoryError"},
            }
        ),
        encoding="utf-8",
    )

    assert _failed_metric_files(seed_dir) == (failed_path,)
    assert not _seed_is_successfully_completed(seed_dir)


def test_completed_seed_without_failed_leaf_is_skipped(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed_123"
    metrics_dir = seed_dir / "metrics"
    metrics_dir.mkdir(parents=True)
    (seed_dir / "run_meta.json").write_text(
        json.dumps({"status": "completed", "records": 1}),
        encoding="utf-8",
    )
    (metrics_dir / "dataset__strategy__split_1.json").write_text(
        json.dumps({"model_metrics": {"rmse": 1.0}, "extra": {}}),
        encoding="utf-8",
    )

    assert not _failed_metric_files(seed_dir)
    assert _seed_is_successfully_completed(seed_dir)
