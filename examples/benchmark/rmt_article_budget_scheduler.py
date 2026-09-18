from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence


ROOT_DIR = Path(__file__).resolve().parents[2]
VALIDATION_SCRIPT = Path(__file__).with_name("rmt_validation_multiseed.py")
DEFAULT_SEEDS = (42, 123, 2026)
DEFAULT_STRATEGIES = ("rmt_contraction", "random", "difficulty")
RESOURCE_LIMIT_MARKERS = (
    "cuda out of memory",
    "torch.cuda.outofmemoryerror",
    "cublas_status_alloc_failed",
    "memoryerror",
)


@dataclass(frozen=True)
class BudgetSeries:
    task: str
    model: str
    budgets: tuple[float, ...]


# Ordered from the safer local-GPU candidates to the configurations that were
# closest to the 16 GiB limit even at one percent.  The scheduler stops a
# dataset/model series after the first budget that still fails in fresh
# processes, so later entries establish a practical local upper bound without
# repeatedly stressing the GPU.
ARTICLE_BUDGET_PLAN: tuple[BudgetSeries, ...] = (
    BudgetSeries("black_friday", "tabpfn", (0.30, 0.50)),
    BudgetSeries("black_friday", "tabicl", (0.30, 0.50)),
    BudgetSeries("nyc-taxi-green-dec-2016", "tabpfn", (0.10, 0.30, 0.50)),
    BudgetSeries("nyc-taxi-green-dec-2016", "tabicl", (0.10, 0.30, 0.50)),
    BudgetSeries("Allstate_Claims_Severity", "tabpfn", (0.10, 0.30, 0.50)),
    BudgetSeries("Allstate_Claims_Severity", "tabicl", (0.10, 0.30, 0.50)),
    BudgetSeries("Airlines_DepDelay_10M", "tabpfn", (0.05, 0.10)),
    BudgetSeries("Airlines_DepDelay_10M", "tabicl", (0.05, 0.10)),
    BudgetSeries("Buzzinsocialmedia_Twitter", "tabpfn", (0.05, 0.10, 0.20)),
    BudgetSeries("Buzzinsocialmedia_Twitter", "tabicl", (0.10, 0.30, 0.50)),
    BudgetSeries("Yolanda", "tabpfn", (0.05, 0.10, 0.20)),
    BudgetSeries("Yolanda", "tabicl", (0.10, 0.30, 0.50)),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run article-scale budgets in fresh GPU processes while sharing "
            "the versioned CPU preprocessing cache."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disk-cache-dir", type=Path, required=True)
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument(
        "--strategy",
        action="append",
        dest="strategies",
        choices=DEFAULT_STRATEGIES,
    )
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _slug(value: str) -> str:
    return "".join(character.lower() if character.isalnum() else "-" for character in value).strip("-")


def _job_output_dir(
    root: Path,
    series: BudgetSeries,
    budget: float,
    strategy: str,
) -> Path:
    budget_tag = f"{int(round(100 * budget)):02d}"
    return root / (
        f"{_slug(series.task)}__{series.model}__budget_{budget_tag}__{strategy}"
    )


def _command(
    *,
    output_dir: Path,
    cache_dir: Path,
    series: BudgetSeries,
    budget: float,
    strategy: str,
    seeds: Sequence[int],
) -> list[str]:
    command = [
        sys.executable,
        str(VALIDATION_SCRIPT),
        "--scale",
        "big",
        "--output-dir",
        str(output_dir),
        "--disk-cache-dir",
        str(cache_dir),
        "--task",
        series.task,
        "--model",
        series.model,
        "--budget",
        str(budget),
        "--strategy",
        strategy,
        "--ensemble-method",
        "voting",
        "--ensemble-method",
        "routed_weighted",
        "--router-mode",
        "spectral",
        "--cluster-algorithm",
        "kmeans",
        "--cluster-algorithm",
        "bisecting_kmeans",
        "--cluster-algorithm",
        "gmm",
        "--no-progress",
        "--skip-full-baseline",
    ]
    for seed in seeds:
        command.extend(("--seed", str(seed)))
    return command


def _append_event(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        **payload,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()


def _write_summary(path: Path, events: list[dict[str, object]]) -> None:
    payload = {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "events": events,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _failed_for_resource_limit(job_dir: Path) -> bool:
    """Distinguish a GPU/RAM limit from transient I/O or service failures."""
    for log_path in job_dir.glob("seed_*/logs/console.log"):
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:].lower()
        except OSError:
            continue
        if any(marker in tail for marker in RESOURCE_LIMIT_MARKERS):
            return True
    return False


def run_scheduler(args: argparse.Namespace) -> int:
    output_root = args.output_dir.resolve()
    cache_dir = args.disk_cache_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    event_path = output_root / "scheduler_events.jsonl"
    summary_path = output_root / "scheduler_summary.json"
    seeds = tuple(args.seeds or DEFAULT_SEEDS)
    selected_tasks = set(args.tasks or ())
    selected_models = set(args.models or ())
    strategies = tuple(args.strategies or DEFAULT_STRATEGIES)
    environment = os.environ.copy()
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_DIR", str(cache_dir))
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "40")
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "1024")
    environment.setdefault("SAMPLING_ZOO_TRAINED_PARTITION_CACHE_SIZE", "1")
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    events: list[dict[str, object]] = []

    for series in ARTICLE_BUDGET_PLAN:
        if selected_tasks and series.task not in selected_tasks:
            continue
        if selected_models and series.model not in selected_models:
            continue
        series_blocked = False
        for budget in series.budgets:
            if series_blocked:
                break
            budget_resource_limited = False
            for strategy in strategies:
                job_dir = _job_output_dir(output_root, series, budget, strategy)
                command = _command(
                    output_dir=job_dir,
                    cache_dir=cache_dir,
                    series=series,
                    budget=budget,
                    strategy=strategy,
                    seeds=seeds,
                )
                descriptor = {
                    "task": series.task,
                    "model": series.model,
                    "budget": budget,
                    "strategy": strategy,
                    "output_dir": str(job_dir),
                }
                print(
                    "[article-scheduler] start "
                    f"task={series.task} model={series.model} "
                    f"budget={budget:g} strategy={strategy}",
                    flush=True,
                )
                if args.dry_run:
                    print(" ".join(command), flush=True)
                    continue
                success = False
                for attempt in range(args.max_retries + 1):
                    completed = subprocess.run(
                        command,
                        cwd=ROOT_DIR,
                        env=environment,
                        check=False,
                    )
                    if completed.returncode == 0:
                        success = True
                        break
                    print(
                        "[article-scheduler] fresh-process retry "
                        f"attempt={attempt + 1}/{args.max_retries + 1} "
                        f"returncode={completed.returncode}",
                        flush=True,
                    )
                event = {
                    **descriptor,
                    "status": "completed" if success else "failed",
                    "attempts": attempt + 1,
                    "returncode": completed.returncode,
                }
                resource_limited = not success and _failed_for_resource_limit(job_dir)
                if not success:
                    event["failure_kind"] = (
                        "resource_limit" if resource_limited else "execution_error"
                    )
                events.append(event)
                _append_event(event_path, event)
                _write_summary(summary_path, events)
                if resource_limited:
                    budget_resource_limited = True
                    break
            if args.dry_run:
                continue
            if budget_resource_limited:
                series_blocked = True
                blocked_event = {
                    "task": series.task,
                    "model": series.model,
                    "budget": budget,
                    "status": "upper_bound_reached",
                    "remaining_budgets_skipped": [
                        value for value in series.budgets if value > budget
                    ],
                }
                events.append(blocked_event)
                _append_event(event_path, blocked_event)
                _write_summary(summary_path, events)
                print(
                    "[article-scheduler] stop higher budgets for "
                    f"task={series.task} model={series.model}",
                    flush=True,
                )
    return 0


def main() -> int:
    args = _parse_args()
    if args.max_retries < 0:
        raise ValueError("--max-retries must be non-negative")
    return run_scheduler(args)


if __name__ == "__main__":
    raise SystemExit(main())
