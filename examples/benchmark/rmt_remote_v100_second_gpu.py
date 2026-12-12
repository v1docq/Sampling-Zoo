from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
VALIDATION_SCRIPT = Path(__file__).with_name("rmt_validation_multiseed.py")
DEFAULT_SEEDS = (42, 123, 2026)
DEFAULT_STRATEGIES = ("rmt_contraction", "random", "difficulty")


@dataclass(frozen=True)
class QueueJob:
    task: str
    model: str
    budget: float
    strategies: tuple[str, ...]
    phase: str
    reason: str


# Jobs are declared by kind below and reordered for deadline yield afterwards.
SECOND_GPU_JOBS: tuple[QueueJob, ...] = (
    QueueJob(
        "Allstate_Claims_Severity",
        "tabicl",
        0.30,
        ("difficulty",),
        "recovery",
        "close the second TabICL budget; previous process was SIGKILLed",
    ),
    QueueJob(
        "Yolanda",
        "tabicl",
        0.30,
        ("rmt_contraction",),
        "recovery",
        "close the second TabICL budget; previous process was SIGKILLed",
    ),
    QueueJob(
        "Buzzinsocialmedia_Twitter",
        "tabicl",
        0.50,
        ("rmt_contraction",),
        "recovery",
        "close the third TabICL budget; previous process was SIGKILLed",
    ),
    QueueJob(
        "Yolanda",
        "tabicl",
        0.50,
        ("rmt_contraction",),
        "recovery",
        "close the third TabICL budget; previous process was SIGKILLed",
    ),
    QueueJob(
        "Allstate_Claims_Severity",
        "tabicl",
        0.50,
        ("rmt_contraction", "difficulty"),
        "recovery",
        "close the third TabICL budget; two strategies were SIGKILLed",
    ),
    QueueJob(
        "black_friday",
        "tabpfn",
        0.75,
        DEFAULT_STRATEGIES,
        "budget75",
        "add the fourth article-grid budget",
    ),
    QueueJob(
        "nyc-taxi-green-dec-2016",
        "tabpfn",
        0.75,
        DEFAULT_STRATEGIES,
        "budget75",
        "add the fourth article-grid budget",
    ),
    QueueJob(
        "black_friday",
        "tabicl",
        0.75,
        DEFAULT_STRATEGIES,
        "budget75",
        "add the fourth article-grid budget",
    ),
    QueueJob(
        "nyc-taxi-green-dec-2016",
        "tabicl",
        0.75,
        DEFAULT_STRATEGIES,
        "budget75",
        "add the fourth article-grid budget",
    ),
    QueueJob(
        "black_friday",
        "tabpfn",
        0.90,
        DEFAULT_STRATEGIES,
        "budget90",
        "add the fifth article-grid budget",
    ),
    QueueJob(
        "nyc-taxi-green-dec-2016",
        "tabpfn",
        0.90,
        DEFAULT_STRATEGIES,
        "budget90",
        "add the fifth article-grid budget",
    ),
    QueueJob(
        "black_friday",
        "tabicl",
        0.90,
        DEFAULT_STRATEGIES,
        "budget90",
        "add the fifth article-grid budget",
    ),
    QueueJob(
        "nyc-taxi-green-dec-2016",
        "tabicl",
        0.90,
        DEFAULT_STRATEGIES,
        "budget90",
        "add the fifth article-grid budget",
    ),
)

# Black Friday is the cheapest unfinished dataset (120,110 prepared training
# rows versus 240,000 for NYC), and its prior 30/50% three-seed jobs completed
# locally in minutes.  Finish its two missing budget layers first, then retry
# the high-risk TabICL SIGKILLs, and leave the much heavier NYC 75/90% layer
# last.  Within each dataset, 75% always precedes 90%.
_QUEUE_PRIORITY = (
    ("black_friday", "tabpfn", 0.75),
    ("black_friday", "tabicl", 0.75),
    ("black_friday", "tabpfn", 0.90),
    ("black_friday", "tabicl", 0.90),
    ("Allstate_Claims_Severity", "tabicl", 0.30),
    ("Yolanda", "tabicl", 0.30),
    ("Buzzinsocialmedia_Twitter", "tabicl", 0.50),
    ("Yolanda", "tabicl", 0.50),
    ("Allstate_Claims_Severity", "tabicl", 0.50),
    ("nyc-taxi-green-dec-2016", "tabpfn", 0.75),
    ("nyc-taxi-green-dec-2016", "tabicl", 0.75),
    ("nyc-taxi-green-dec-2016", "tabpfn", 0.90),
    ("nyc-taxi-green-dec-2016", "tabicl", 0.90),
)
_QUEUE_PRIORITY_INDEX = {
    key: index for index, key in enumerate(_QUEUE_PRIORITY)
}
SECOND_GPU_JOBS = tuple(
    sorted(
        SECOND_GPU_JOBS,
        key=lambda job: _QUEUE_PRIORITY_INDEX[(job.task, job.model, job.budget)],
    )
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the balanced second-GPU camera-ready recovery queue with "
            "host, cgroup, process-tree, and GPU memory diagnostics."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--disk-cache-dir", type=Path, required=True)
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument(
        "--phase",
        action="append",
        choices=("recovery", "budget75", "budget90"),
        dest="phases",
        help="Run only selected queue phases; repeat to select several.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Retries after the first attempt. Default 0 avoids wasting deadline time.",
    )
    parser.add_argument(
        "--resource-sample-seconds",
        type=float,
        default=30.0,
        help="Interval for process-tree/cgroup/GPU diagnostics.",
    )
    parser.add_argument(
        "--limit-jobs",
        type=int,
        help="Run only the first N selected strategy jobs.",
    )
    parser.add_argument(
        "--sanity-check-seconds",
        type=float,
        help=(
            "Stop the first selected job and its process tree after this many "
            "seconds. The deliberate stop is recorded as sanity_passed."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _slug(value: str) -> str:
    return "".join(
        character.lower() if character.isalnum() else "-"
        for character in value
    ).strip("-")


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    value = _read_text(path)
    if value is None or value == "max":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _key_value_file(path: Path) -> dict[str, int | str]:
    text = _read_text(path)
    if not text:
        return {}
    result: dict[str, int | str] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            result[parts[0].rstrip(":")] = int(parts[1])
        except ValueError:
            result[parts[0].rstrip(":")] = parts[1]
    return result


def _cgroup_directory() -> Path | None:
    text = _read_text(Path("/proc/self/cgroup"))
    if text:
        for line in text.splitlines():
            fields = line.split(":", maxsplit=2)
            if len(fields) == 3 and fields[0] == "0":
                candidate = Path("/sys/fs/cgroup") / fields[2].lstrip("/")
                if candidate.exists():
                    return candidate
    root = Path("/sys/fs/cgroup")
    return root if root.exists() else None


def _cgroup_snapshot() -> dict[str, Any]:
    directory = _cgroup_directory()
    if directory is None:
        return {}
    result: dict[str, Any] = {"path": str(directory)}
    for name in (
        "memory.current",
        "memory.peak",
        "memory.max",
        "memory.swap.current",
        "memory.swap.max",
        "pids.current",
        "pids.max",
    ):
        raw = _read_text(directory / name)
        if raw is not None:
            result[name] = None if raw == "max" else int(raw)
    for name in ("memory.events", "memory.events.local"):
        values = _key_value_file(directory / name)
        if values:
            result[name] = values
    return result


def _process_tree(root_pid: int) -> list[int]:
    pending = [root_pid]
    found: list[int] = []
    seen: set[int] = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if not Path(f"/proc/{pid}").exists():
            continue
        found.append(pid)
        children = _read_text(Path(f"/proc/{pid}/task/{pid}/children")) or ""
        pending.extend(int(value) for value in children.split() if value.isdigit())
    return found


def _process_tree_memory(root_pid: int) -> dict[str, Any]:
    total_rss_kib = 0
    total_vmsize_kib = 0
    max_hwm_kib = 0
    pids = _process_tree(root_pid)
    for pid in pids:
        status = _key_value_file(Path(f"/proc/{pid}/status"))
        total_rss_kib += int(status.get("VmRSS", 0) or 0)
        total_vmsize_kib += int(status.get("VmSize", 0) or 0)
        max_hwm_kib = max(max_hwm_kib, int(status.get("VmHWM", 0) or 0))
    return {
        "root_pid": root_pid,
        "process_count": len(pids),
        "rss_bytes": total_rss_kib * 1024,
        "virtual_bytes": total_vmsize_kib * 1024,
        "largest_process_hwm_bytes": max_hwm_kib * 1024,
    }


def _gpu_snapshot() -> list[dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    command = [
        executable,
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            rows.append(
                {
                    "index": int(fields[0]),
                    "name": fields[1],
                    "memory_used_mib": int(fields[2]),
                    "memory_total_mib": int(fields[3]),
                    "utilization_percent": int(fields[4]),
                }
            )
        except ValueError:
            continue
    return rows


def _resource_snapshot(process: subprocess.Popen[Any]) -> dict[str, Any]:
    return {
        "timestamp": _timestamp(),
        "process": _process_tree_memory(process.pid),
        "host_memory_kib": _key_value_file(Path("/proc/meminfo")),
        "cgroup": _cgroup_snapshot(),
        "gpus": _gpu_snapshot(),
    }


def _event_counter(snapshot: dict[str, Any], key: str) -> int:
    cgroup = snapshot.get("cgroup", {})
    for event_file in ("memory.events.local", "memory.events"):
        events = cgroup.get(event_file, {}) if isinstance(cgroup, dict) else {}
        if key in events:
            return int(events[key])
    return 0


def _signal_name(returncode: int) -> str | None:
    if returncode >= 0:
        return None
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return f"signal_{-returncode}"


def _command(
    job: QueueJob,
    strategy: str,
    output_root: Path,
    cache_dir: Path,
    seeds: tuple[int, ...],
) -> tuple[list[str], Path]:
    budget_tag = f"{int(round(100 * job.budget)):02d}"
    job_dir = output_root / (
        f"{_slug(job.task)}__{job.model}__budget_{budget_tag}__{strategy}"
    )
    command = [
        sys.executable,
        str(VALIDATION_SCRIPT),
        "--scale",
        "big",
        "--output-dir",
        str(job_dir),
        "--disk-cache-dir",
        str(cache_dir),
        "--task",
        job.task,
        "--model",
        job.model,
        "--budget",
        str(job.budget),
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
    return command, job_dir


def _run_attempt(
    command: list[str],
    *,
    job_dir: Path,
    environment: dict[str, str],
    sample_seconds: float,
    max_runtime_seconds: float | None = None,
) -> tuple[int, dict[str, Any]]:
    job_dir.mkdir(parents=True, exist_ok=True)
    resource_path = job_dir / "resource_usage.jsonl"
    process = subprocess.Popen(
        command,
        cwd=ROOT_DIR,
        env=environment,
        start_new_session=True,
    )
    started = time.monotonic()
    snapshots: list[dict[str, Any]] = []
    terminated_for_sanity_check = False
    try:
        while True:
            snapshot = _resource_snapshot(process)
            snapshots.append(snapshot)
            _append_jsonl(resource_path, snapshot)
            elapsed = time.monotonic() - started
            remaining = (
                None
                if max_runtime_seconds is None
                else max_runtime_seconds - elapsed
            )
            if remaining is not None and remaining <= 0:
                terminated_for_sanity_check = True
                os.killpg(process.pid, signal.SIGINT)
                try:
                    returncode = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        returncode = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        returncode = process.wait(timeout=10)
                break
            wait_seconds = (
                sample_seconds
                if remaining is None
                else max(0.1, min(sample_seconds, remaining))
            )
            try:
                returncode = process.wait(timeout=wait_seconds)
                break
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
        raise
    final_snapshot = _resource_snapshot(process)
    snapshots.append(final_snapshot)
    _append_jsonl(resource_path, final_snapshot)

    rss_values = [
        int(item.get("process", {}).get("rss_bytes", 0) or 0)
        for item in snapshots
    ]
    available_values = [
        int(item.get("host_memory_kib", {}).get("MemAvailable", 0) or 0) * 1024
        for item in snapshots
    ]
    gpu_values = [
        int(gpu.get("memory_used_mib", 0) or 0)
        for item in snapshots
        for gpu in item.get("gpus", [])
    ]
    first, last = snapshots[0], snapshots[-1]
    diagnostics = {
        "duration_sec": time.monotonic() - started,
        "sample_count": len(snapshots),
        "max_process_tree_rss_bytes": max(rss_values, default=0),
        "min_host_available_bytes": min(available_values, default=0),
        "max_gpu_memory_used_mib": max(gpu_values, default=0),
        "cgroup_oom_delta": _event_counter(last, "oom") - _event_counter(first, "oom"),
        "cgroup_oom_kill_delta": (
            _event_counter(last, "oom_kill") - _event_counter(first, "oom_kill")
        ),
        "cgroup_memory_peak_bytes": last.get("cgroup", {}).get("memory.peak"),
        "resource_log": str(resource_path),
        "terminated_for_sanity_check": terminated_for_sanity_check,
    }
    return returncode, diagnostics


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
    event_path = output_root / "second_gpu_scheduler_events.jsonl"
    seeds = tuple(args.seeds or DEFAULT_SEEDS)
    selected_tasks = set(args.tasks or ())
    selected_models = set(args.models or ())
    selected_phases = set(args.phases or ())

    environment = os.environ.copy()
    environment.setdefault("TABPFN_DEVICE", "cuda")
    environment.setdefault("TABPFN_IGNORE_PRETRAINING_LIMITS", "1")
    environment.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_DIR", str(cache_dir))
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "40")
    environment.setdefault("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "1024")
    environment.setdefault("SAMPLING_ZOO_TRAINED_PARTITION_CACHE_SIZE", "1")
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    environment.setdefault("MALLOC_ARENA_MAX", "2")
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")

    expanded_jobs = [
        (job, strategy)
        for job in SECOND_GPU_JOBS
        if not selected_tasks or job.task in selected_tasks
        if not selected_models or job.model in selected_models
        if not selected_phases or job.phase in selected_phases
        for strategy in job.strategies
    ]
    if args.sanity_check_seconds is not None:
        expanded_jobs = expanded_jobs[:1]
    elif args.limit_jobs is not None:
        expanded_jobs = expanded_jobs[: args.limit_jobs]
    failures = 0
    for index, (job, strategy) in enumerate(expanded_jobs, start=1):
        command, job_dir = _command(job, strategy, output_root, cache_dir, seeds)
        print(
            f"[second-gpu] job={index}/{len(expanded_jobs)} phase={job.phase} "
            f"task={job.task} model={job.model} budget={job.budget:g} "
            f"strategy={strategy} reason={job.reason}",
            flush=True,
        )
        if args.dry_run:
            print(" ".join(command), flush=True)
            continue

        success = False
        returncode = 0
        diagnostics: dict[str, Any] = {}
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
                    "queue_total": len(expanded_jobs),
                    "phase": job.phase,
                    "reason": job.reason,
                    "task": job.task,
                    "model": job.model,
                    "budget": job.budget,
                    "strategy": strategy,
                    "output_dir": str(job_dir),
                    "attempt": attempt,
                    "returncode": returncode,
                    "signal": _signal_name(returncode),
                    **diagnostics,
                },
            )
            if returncode == 0:
                success = True
                break
            if diagnostics.get("terminated_for_sanity_check"):
                success = True
                print(
                    "[second-gpu] sanity-check time reached; process tree "
                    "stopped as requested",
                    flush=True,
                )
                break
            print(
                f"[second-gpu] attempt={attempt}/{args.max_retries + 1} "
                f"failed returncode={returncode} "
                f"oom_kill_delta={diagnostics.get('cgroup_oom_kill_delta')}",
                flush=True,
            )

        _append_jsonl(
            event_path,
            {
                "timestamp": _timestamp(),
                "event": "job_finished",
                "queue_index": index,
                "queue_total": len(expanded_jobs),
                "phase": job.phase,
                "task": job.task,
                "model": job.model,
                "budget": job.budget,
                "strategy": strategy,
                "output_dir": str(job_dir),
                "status": (
                    "sanity_passed"
                    if diagnostics.get("terminated_for_sanity_check")
                    else "completed" if success else "failed"
                ),
                "attempts": attempt,
                "returncode": returncode,
                "signal": _signal_name(returncode),
                **diagnostics,
            },
        )
        if not success:
            failures += 1
            print("[second-gpu] failed; continue with the next queue item", flush=True)

    print(
        f"[second-gpu] queue finished jobs={len(expanded_jobs)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
