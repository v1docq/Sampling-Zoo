from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
VALIDATION_SCRIPT = Path(__file__).with_name("rmt_validation_multiseed.py")
DEFAULT_SEEDS = (42,)

from rmt_remote_v100_second_gpu import (  # noqa: E402
    _append_jsonl,
    _run_attempt,
    _signal_name,
    _timestamp,
)


@dataclass(frozen=True)
class DirectReferenceJob:
    task: str
    model: str
    budget: float
    reason: str


# The accepted-paper TabICL references already use a larger direct context
# than the proposed one-chunk comparison: full train for five large datasets
# and 10% for Airlines.  Only the six under-sized TabPFN references are rerun.
# Budgets are rounded slightly upward from the largest chunk in each selected
# successful RMT configuration, while remaining below TabPFN's 50k-row limit.
# Expected shorter jobs are placed first to maximize deadline yield.
DIRECT_REFERENCE_JOBS: tuple[DirectReferenceJob, ...] = (
    DirectReferenceJob(
        "Allstate_Claims_Severity",
        "tabpfn",
        0.295,
        "about 39,999 rows; old largest RMT chunk was 39,884",
    ),
    DirectReferenceJob(
        "black_friday",
        "tabpfn",
        0.400,
        "about 48,044 rows; old largest RMT chunk was 48,003",
    ),
    DirectReferenceJob(
        "Yolanda",
        "tabpfn",
        0.144,
        "about 34,560 rows; old largest RMT chunk was 34,413",
    ),
    DirectReferenceJob(
        "Buzzinsocialmedia_Twitter",
        "tabpfn",
        0.112,
        "about 26,880 rows; old largest RMT chunk was 26,712",
    ),
    DirectReferenceJob(
        "nyc-taxi-green-dec-2016",
        "tabpfn",
        0.178,
        "about 42,720 rows; old largest successful RMT chunk was 42,678",
    ),
    DirectReferenceJob(
        "Airlines_DepDelay_10M",
        "tabpfn",
        0.051,
        "about 12,240 rows; old largest RMT chunk was 12,146; largest test set, run last",
    ),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one-seed TabPFN direct references using approximately one "
            "successful RMT chunk worth of rows."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disk-cache-dir", type=Path, required=True)
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--model", action="append", choices=("tabpfn",), dest="models")
    parser.add_argument("--limit-jobs", type=int)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--resource-sample-seconds", type=float, default=30.0)
    parser.add_argument("--sanity-check-seconds", type=float)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _slug(value: str) -> str:
    return "".join(
        character.lower() if character.isalnum() else "-"
        for character in value
    ).strip("-")


def _command(
    job: DirectReferenceJob,
    output_root: Path,
    cache_dir: Path,
    seeds: tuple[int, ...],
) -> tuple[list[str], Path]:
    budget_tag = f"{int(round(100 * job.budget)):02d}"
    job_dir = output_root / (
        f"{_slug(job.task)}__{job.model}__direct_budget_{budget_tag}"
    )
    command = [
        sys.executable,
        str(VALIDATION_SCRIPT),
        "--scale",
        "big",
        "--direct-only",
        "--full-dataset-budget",
        str(job.budget),
        "--output-dir",
        str(job_dir),
        "--disk-cache-dir",
        str(cache_dir),
        "--task",
        job.task,
        "--model",
        job.model,
        "--no-progress",
    ]
    for seed in seeds:
        command.extend(("--seed", str(seed)))
    return command, job_dir


def main() -> int:
    args = _parse_args()
    if args.max_retries < 0:
        raise ValueError("--max-retries must be non-negative")
    if args.resource_sample_seconds < 1:
        raise ValueError("--resource-sample-seconds must be at least 1")
    if args.limit_jobs is not None and args.limit_jobs < 1:
        raise ValueError("--limit-jobs must be positive")
    if args.sanity_check_seconds is not None and args.sanity_check_seconds < 1:
        raise ValueError("--sanity-check-seconds must be at least 1")

    output_root = args.output_dir.resolve()
    cache_dir = args.disk_cache_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    event_path = output_root / "direct_reference_scheduler_events.jsonl"
    seeds = tuple(args.seeds or DEFAULT_SEEDS)
    selected_tasks = set(args.tasks or ())
    selected_models = set(args.models or ())
    jobs = [
        job
        for job in DIRECT_REFERENCE_JOBS
        if not selected_tasks or job.task in selected_tasks
        if not selected_models or job.model in selected_models
    ]
    if args.sanity_check_seconds is not None:
        jobs = jobs[:1]
    elif args.limit_jobs is not None:
        jobs = jobs[: args.limit_jobs]

    environment = os.environ.copy()
    environment.setdefault("TABPFN_DEVICE", "cuda")
    environment.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_DIR", str(cache_dir))
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "40")
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "1024")
    environment.setdefault("SAMPLING_ZOO_TRAINED_PARTITION_CACHE_SIZE", "0")
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("MALLOC_ARENA_MAX", "2")
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")

    failures = 0
    for index, job in enumerate(jobs, start=1):
        command, job_dir = _command(job, output_root, cache_dir, seeds)
        print(
            f"[direct-reference] job={index}/{len(jobs)} task={job.task} "
            f"model={job.model} budget={job.budget:g} context=single "
            f"reason={job.reason}",
            flush=True,
        )
        if args.dry_run:
            print(" ".join(command), flush=True)
            continue

        success = False
        returncode = 0
        diagnostics: dict[str, Any] = {}
        attempt = 0
        for attempt in range(1, args.max_retries + 2):
            returncode, diagnostics = _run_attempt(
                command,
                job_dir=job_dir,
                environment=environment,
                sample_seconds=args.resource_sample_seconds,
                max_runtime_seconds=args.sanity_check_seconds,
            )
            _append_jsonl(
                event_path,
                {
                    "timestamp": _timestamp(),
                    "event": "attempt_finished",
                    "queue_index": index,
                    "queue_total": len(jobs),
                    "task": job.task,
                    "model": job.model,
                    "budget": job.budget,
                    "context": "single",
                    "output_dir": str(job_dir),
                    "attempt": attempt,
                    "returncode": returncode,
                    "signal": _signal_name(returncode),
                    **diagnostics,
                },
            )
            if returncode == 0 or diagnostics.get("terminated_for_sanity_check"):
                success = True
                break
            print(
                f"[direct-reference] attempt={attempt}/{args.max_retries + 1} "
                f"failed returncode={returncode} "
                f"signal={_signal_name(returncode)} "
                f"oom_kill_delta={diagnostics.get('cgroup_oom_kill_delta')}",
                flush=True,
            )

        status = (
            "sanity_passed"
            if diagnostics.get("terminated_for_sanity_check")
            else "completed" if success else "failed"
        )
        _append_jsonl(
            event_path,
            {
                "timestamp": _timestamp(),
                "event": "job_finished",
                "queue_index": index,
                "queue_total": len(jobs),
                "task": job.task,
                "model": job.model,
                "budget": job.budget,
                "context": "single",
                "output_dir": str(job_dir),
                "status": status,
                "attempts": attempt,
                "returncode": returncode,
                "signal": _signal_name(returncode),
                **diagnostics,
            },
        )
        if not success:
            failures += 1
            print("[direct-reference] failed; continue with next pair", flush=True)

    print(
        f"[direct-reference] queue finished jobs={len(jobs)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
