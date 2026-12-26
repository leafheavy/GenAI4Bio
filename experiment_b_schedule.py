"""Resume the Experiment B probes, target training and held-out fold evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiment_b_evaluate import FORMAL, calibration_dir, diagnostic_dir, evaluate_fold, logged, run_diagnostic
from experiment_b_queue import (
    CODE, FOLDS, PROFILE_STARTS, RUN, SEEDS, job_dir, lock, project_dir,
    read_json, source_dir, target_dir, train_one, utc_now, write_state,
)


PROFILES = {
    "24GB": (
        *((d, m) for d in ("dataset2", "dataset3", "dataset8", "dataset7", "dataset6")
          for m in ("source_flow", "stdiff")),
        ("dataset15", "stdiff"), ("dataset11", "stdiff"),
    ),
    "48G": PROFILE_STARTS["48G"],
}
TERMINAL = {"complete", "gate_failed", "failed"}
RESUMABLE = CODE / "experiment_b_resumable.py"


def info(path: Path) -> dict:
    return read_json(path) if path.is_file() else {}


def signature(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pairing_summary(path: Path) -> dict:
    report = read_json(path)
    calibration = report["calibration"]
    return {
        "dataset": report["dataset"], "model": report["method"], "fold": report["fold"],
        "data_hashes": report["data_hashes"], "gene_fold_sha256": signature(report["missing_genes"]),
        "split_sha256": signature(report["target_split"]), "test_sha256": signature(report["target_split"]["test"]),
        "evaluated_spots": len(report["evaluated_spot_indices"]),
        "evaluated_spots_sha256": signature(report["evaluated_spot_indices"]),
        "calibration_sha256": calibration["sha256"], "selected_delta": calibration["selected_delta"],
        "target_seeds": [target["model_seed"] for target in report["target_runs"]],
        "gate_override": report["settings"]["allow_failed_performance"],
    }


def link_file(original: Path, destination: Path) -> None:
    original = original.resolve(strict=True)
    if destination.is_symlink() and destination.resolve(strict=True) == original:
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Run view link differs: {destination}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(original)


def extend_view(view: Path, original: Path, fold: int) -> None:
    contracts = {
        "experiment.json": ("method", "preprocessing", "dataset", "model", "settings", "training_domain", "target_spot_split"),
        "data_info.json": ("dataset", "sc_sha256", "spatial_sha256", "genes", "spatial_shape_raw", "sc_shape_raw"),
        "gene_folds.json": (),
    }
    for name, keys in contracts.items():
        saved, candidate = view / name, original / name
        if saved.is_file():
            left, right = read_json(saved), read_json(candidate)
            if keys:
                matches = all(left.get(key) == right.get(key) for key in keys)
            else:
                matches = left == right
            if not matches:
                raise ValueError(f"{name} in {original} differs from the run view at {view}.")
        else:
            link_file(candidate, saved)
    checkpoint = Path("checkpoints") / f"fold_{fold:02d}.pt"
    link_file(original / checkpoint, view / checkpoint)


def run_views(dataset: str, method: str, fold: int) -> tuple[Path, list[Path]]:
    root = job_dir(dataset, method)
    with lock(root / "views.lock"):
        source = source_dir(dataset, method, fold)
        if method == "source_flow":
            source = root / "source"
            for number in FOLDS:
                extend_view(source, source_dir(dataset, method, number), number)
        targets = []
        for seed in SEEDS:
            target = root / f"target_model{seed}"
            extend_view(target, target_dir(dataset, method, fold, seed), fold)
            targets.append(target)
    return source, targets


def source_performance(dataset: str, fold: int) -> dict:
    root = source_dir(dataset, "source_flow", fold)
    value = read_json(root / "source_flow_performance.json")[f"fold_{fold:02d}"]
    return {k: value.get(k) for k in ("passed", "relative_mse", "median_SPCC", "validation_cfm_loss")}


def target_states(dataset: str, method: str, fold: int) -> list[dict]:
    return [info(target_dir(dataset, method, fold, seed).with_suffix(".json")) for seed in SEEDS]


def record_provenance(output: Path, source: Path, targets: list[Path], fold: int) -> None:
    report = read_json(output / "summary.json")
    checkpoint = Path("checkpoints") / f"fold_{fold:02d}.pt"
    write_state(output / "checkpoint_origins.json", {
        "source": {"path": str((source / checkpoint).resolve()), "sha256": report["source_checkpoint_sha256"]},
        "targets": [
            {"seed": seed, "path": str((target / checkpoint).resolve()), "sha256": item["checkpoint_sha256"]}
            for seed, target, item in zip(SEEDS, targets, report["target_runs"])
        ],
        "pairing": pairing_summary(output / "summary.json"),
    })


def is_oom(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 65536))
        log = handle.read().lower()
    return b"out of memory" in log or b"cudnn_status_alloc_failed" in log


def evaluation_batch(dataset: str, method: str, fold: int, source: Path, targets: list[Path], cal: Path,
                     gpu: int, allow_failed: bool) -> int:
    root = job_dir(dataset, method)
    state = root / "evaluation_batch.json"
    with lock(state.with_suffix(".lock")):
        if state.is_file():
            return int(read_json(state)["batch_size"])
        for batch_size in (256, 128, 64, 32, 16):
            name = f"batch_probe/{dataset}_{method}/batch{batch_size}"
            output = RUN / "diagnostics" / "batch_probe" / f"{dataset}_{method}" / f"batch{batch_size}"
            started = time.monotonic()
            try:
                evaluate_fold(
                    name, source, targets, fold, cal, output,
                    {**FORMAL, "batch-size": batch_size, "max-spots": 1}, gpu, allow_failed=allow_failed,
                )
            except RuntimeError:
                last_run = info(RUN / "state" / name / "evaluate/latest.json")
                if not last_run.get("log") or not is_oom(Path(last_run["log"])):
                    raise
                continue
            last_run = info(RUN / "state" / name / "evaluate/latest.json")
            write_state(state, {
                "batch_size": batch_size, "benchmark_fold": fold, "benchmark_spots": 1,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "started": last_run.get("started"), "finished": last_run.get("finished"),
                "sampled_peak_gpu_mib": last_run.get("sampled_peak_gpu_mib"),
                "formal_settings": {**FORMAL, "batch-size": batch_size}, "gpu": gpu,
            })
            return batch_size
        raise RuntimeError(f"All evaluation batch sizes exhausted GPU memory for {dataset} {method}.")


def run_formal(dataset: str, method: str, fold: int, gpu: int, *, diagnostic: bool = False) -> tuple[str, dict]:
    if diagnostic and (dataset, method) != ("dataset15", "source_flow"):
        raise ValueError("The five-fold gate-override diagnostic is reserved for dataset15 Flow.")
    states = target_states(dataset, method, fold)
    if any(state.get("status") not in {"complete", "gate_failed"} for state in states):
        raise RuntimeError("Three completed target checkpoints are required.")
    gates = {}
    if method == "source_flow":
        gates = {
            "source": source_performance(dataset, fold),
            "targets": {str(seed): state.get("performance", {}) for seed, state in zip(SEEDS, states)},
        }
        failed = gates["source"]["passed"] is not True or any(
            record.get("passed") is not True for record in gates["targets"].values()
        )
        if failed and not diagnostic:
            return "gate_failed", {"gates": gates}
    source, targets = run_views(dataset, method, fold)
    cal = calibration_dir(dataset, fold, source, targets[0])
    batch_size = evaluation_batch(dataset, method, fold, source, targets, cal, gpu, diagnostic)
    tag = "gate_diagnostics" if diagnostic else "formal"
    root = RUN / "diagnostics" / "gate_diagnostics" / f"{dataset}_{method}" if diagnostic else job_dir(dataset, method)
    output = root / "evaluation" / f"fold{fold}"
    name = f"{tag}/{dataset}_{method}/fold{fold}"
    evaluate_fold(
        name, source, targets, fold, cal, output, {**FORMAL, "batch-size": batch_size}, gpu,
        allow_failed=diagnostic, resume_spots=root / "resume" / f"fold{fold}",
    )
    record_provenance(output, source, targets, fold)
    return "complete", {"gates": gates, "result": str(output / "summary.json")}


def task_state(stage: str, dataset: str, method: str, fold: int) -> Path:
    return RUN / "schedule" / stage / f"{dataset}_{method}" / f"fold{fold}.json"


def status(stage: str, dataset: str, method: str, fold: int) -> str | None:
    return info(task_state(stage, dataset, method, fold)).get("status")


def do_task(stage: str, dataset: str, method: str, fold: int, gpu: int) -> tuple[str, dict]:
    if stage == "probe":
        result = run_diagnostic(dataset, method, gpu)
        if result != "complete":
            return result, {}
        output = diagnostic_dir(dataset, method)
        match = pairing_summary(output / "summary.json")
        write_state(output / "pairing.json", match)
        other = "stdiff" if method == "source_flow" else "source_flow"
        other_output = diagnostic_dir(dataset, other) / "summary.json"
        if other_output.is_file():
            left, right = match, pairing_summary(other_output)
            changes = [
                key for key in left if key not in ("model", "gate_override")
                and left[key] != right[key]
            ]
            write_state(output.parent / f"{dataset}_pair.json", {
                "status": "matched" if not changes else "mismatch", "differences": changes, "pairing": match,
            })
            if changes:
                raise ValueError(f"Paired diagnostics differ in {changes}.")
        return "complete", {"pairing": match}
    if stage == "training":
        results = {str(seed): train_one(dataset, method, fold, seed, gpu) for seed in SEEDS}
        if "failed" in results.values():
            raise RuntimeError(f"Target training failed for {results}.")
        return "complete", {"seed_statuses": results}
    return run_formal(dataset, method, fold, gpu, diagnostic=stage == "gate_diagnostics")


def take_task(stage: str, dataset: str, method: str, fold: int, gpu: int) -> bool:
    file = task_state(stage, dataset, method, fold)
    if info(file).get("status") in TERMINAL:
        return False
    if stage == "probe":
        current = info(RUN / "state" / "diagnostics" / f"{dataset}_{method}" / "job.json")
        if current.get("status") == "running" and current.get("gpu") != gpu:
            return False
    try:
        with lock(file.with_suffix(".lock"), blocking=False):
            previous = info(file)
            if previous.get("status") in TERMINAL:
                return False
            active = {"status": "running", "gpu": gpu, "started": utc_now(), "failures": previous.get("failures", 0)}
            write_state(file, active)
            try:
                outcome, extra = do_task(stage, dataset, method, fold, gpu)
            except Exception as error:
                active["failures"] += 1
                outcome = "failed" if active["failures"] >= 2 else "retry"
                extra = {"error": repr(error)}
            write_state(file, {**active, "status": outcome, "finished": utc_now(), **extra})
            print(f"{utc_now()} {stage} {dataset} {method} fold {fold} {outcome}", flush=True)
            return True
    except BlockingIOError:
        return False


def summarize_dataset(dataset: str, method: str, *, diagnostic: bool = False) -> None:
    stage = "gate_diagnostics" if diagnostic else "formal"
    root = RUN / "diagnostics" / stage / f"{dataset}_{method}" if diagnostic else job_dir(dataset, method)
    with lock(root / "summary.lock"):
        folds = {str(fold): info(task_state(stage, dataset, method, fold)) for fold in FOLDS}
        write_state(root / "coverage.json", {"dataset": dataset, "method": method, "stage": stage, "folds": folds})
        directories = [root / "evaluation" / f"fold{fold}" for fold in FOLDS]
        if not all((directory / "summary.json").is_file() for directory in directories):
            return
        output = root / "summary"
        if (output / "summary.json").is_file():
            return
        staging = output.with_name(f".summary_{time.time_ns()}")
        command = [sys.executable, "-Bu", str(CODE / "experiment_b.py"), "summarize"]
        for directory in directories:
            command.extend(("--fold-dir", str(directory)))
        try:
            logged(f"{stage}/{dataset}_{method}/summarize", [*command, "--output-dir", str(staging)])
            staging.rename(output)
        except RuntimeError as error:
            write_state(root / "summary_failure.json", {"error": str(error), "time": utc_now()})


def all_terminal(stage: str, jobs: list[tuple[str, str, int]]) -> bool:
    return all(status(stage, *job) in TERMINAL for job in jobs)


def stop_file(gpu: int) -> Path:
    return RUN / "control" / f"gpu{gpu}.pause"


def worker(profile: str, gpu: int) -> None:
    pairs = PROFILES[profile]
    probes = [(dataset, method, 1) for dataset, method in pairs]
    folds = [(dataset, method, fold) for fold in FOLDS for dataset, method in pairs]
    with lock(RUN / "locks" / f"schedule_gpu{gpu}.lock", blocking=False):
        while not stop_file(gpu).is_file():
            if any(take_task("probe", *task, gpu) for task in probes):
                continue
            eligible = [task for task in folds if status("probe", *task[:2], 1) in TERMINAL]
            if any(take_task("training", *task, gpu) for task in eligible):
                continue
            if not all_terminal("probe", probes) or not all_terminal("training", folds) or not RESUMABLE.is_file():
                time.sleep(15)
                continue
            if any(take_task("formal", *task, gpu) for task in folds):
                continue
            if not all_terminal("formal", folds):
                time.sleep(15)
                continue
            for dataset, method in pairs:
                summarize_dataset(dataset, method)
            failed_gates = [
                task for task in folds if task[1] == "source_flow"
                and task[0] == "dataset15"
            ]
            if any(take_task("gate_diagnostics", *task, gpu) for task in failed_gates):
                continue
            if all_terminal("gate_diagnostics", failed_gates):
                for dataset, method in dict.fromkeys((d, m) for d, m, _ in failed_gates):
                    summarize_dataset(dataset, method, diagnostic=True)
                print(f"{utc_now()} queue finished", flush=True)
                return
            time.sleep(15)


def is_live(pid: int) -> bool:
    command = Path(f"/proc/{pid}/cmdline")
    try:
        return str(Path(__file__).resolve()).encode() in command.read_bytes().split(b"\x00")
    except FileNotFoundError:
        return False


def launch(profile: str) -> None:
    with lock(RUN / "locks" / "launch_schedule.lock"):
        file = RUN / "schedule" / "plan.json"
        plan = {
            "profile": profile, "models": PROFILES[profile], "folds": FOLDS, "target_seeds": SEEDS,
            "stages": ["probe", "training", "formal", "gate_diagnostics"],
            "formal_scientific_settings": {key: value for key, value in FORMAL.items() if key != "batch-size"},
            "batch_probe_candidates": (256, 128, 64, 32, 16),
            "queue_control": str(Path(__file__).resolve()),
        }
        if file.is_file() and info(file).get("profile") != profile:
            raise ValueError("An existing queue is associated with another server profile.")
        write_state(file, plan)
        for gpu in (0, 1):
            file = RUN / "state" / f"schedule_gpu{gpu}.json"
            previous = info(file)
            if previous.get("pid") and is_live(previous["pid"]):
                print(json.dumps(previous))
                continue
            if stop_file(gpu).is_file():
                continue
            log = RUN / "logs" / f"schedule_gpu{gpu}.log"
            with log.open("a", encoding="utf-8") as handle:
                child = subprocess.Popen(
                    [sys.executable, "-Bu", str(Path(__file__).resolve()), "worker", "--profile", profile, "--gpu", str(gpu)],
                    cwd=project_dir(), stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            state = {"gpu": gpu, "pid": child.pid, "profile": profile, "started": utc_now(), "log": str(log)}
            write_state(file, state)
            print(json.dumps(state))


def pause(gpu: int, interrupt: bool) -> None:
    write_state(stop_file(gpu), {"paused": utc_now(), "gpu": gpu})
    state = info(RUN / "state" / f"schedule_gpu{gpu}.json")
    pid = state.get("pid")
    if interrupt and pid and is_live(pid) and os.getpgid(pid) == pid:
        os.killpg(pid, signal.SIGTERM)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("launch", "worker"):
        command = sub.add_parser(action)
        command.add_argument("--profile", required=True, choices=PROFILES)
        if action == "worker":
            command.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    for action in ("pause", "resume"):
        command = sub.add_parser(action)
        command.add_argument("--gpu", required=True, type=int, choices=(0, 1))
        if action == "pause":
            command.add_argument("--interrupt", action="store_true")
    args = parser.parse_args()
    if args.action == "launch":
        launch(args.profile)
    elif args.action == "worker":
        worker(args.profile, args.gpu)
    elif args.action == "pause":
        pause(args.gpu, args.interrupt)
    else:
        stop_file(args.gpu).unlink(missing_ok=True)
        launch(read_json(RUN / "schedule/plan.json")["profile"])


if __name__ == "__main__":
    main()
