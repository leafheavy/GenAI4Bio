"""Run fold diagnostics and shared calibration for the Experiment B queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from experiment_b_queue import (
    CODE, DATASETS, PROFILE_STARTS, RUN, SEEDS, execution_env, gpu_uuid,
    lock, project_dir, read_json, source_dir, target_dir, train_one, utc_now, write_state,
)


FORMAL = {
    "num-times": 8, "fit-samples": 128, "evaluation-samples": 128,
    "rff-features": 32, "ridge": "1e-4", "ode-steps": 20, "batch-size": 16,
    "max-spots": 0, "seed": 1202,
}
DIAGNOSTIC = {
    **FORMAL, "num-times": 4, "fit-samples": 16, "evaluation-samples": 16,
    "rff-features": 16, "ode-steps": 375, "batch-size": 32, "max-spots": 8,
}


def diagnostic_dir(dataset: str, method: str) -> Path:
    return RUN / "diagnostics" / "fold1_seed1212" / f"{dataset}_{method}"


def logged(name: str, command: list[str], *, gpu: int | None = None) -> Path:
    log = RUN / "logs" / name / f"{time.time_ns()}.log"
    status = RUN / "state" / name / "latest.json"
    log.parent.mkdir(parents=True, exist_ok=True)

    def execute(device: str) -> None:
        with log.open("x", encoding="utf-8") as handle:
            child = subprocess.Popen(
                command, cwd=project_dir(), env=execution_env(device), stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT,
            )
            state = {
                "status": "running", "command": command, "pid": child.pid, "gpu": gpu,
                "started": utc_now(), "log": str(log),
            }
            write_state(status, state)
            if gpu is not None and name.startswith("batch_probe/"):
                peak = 0
                while child.poll() is None:
                    memory = subprocess.run(
                        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True,
                    )
                    if memory.returncode == 0 and memory.stdout.strip().isdigit():
                        peak = max(peak, int(memory.stdout.strip()))
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
                code = child.returncode
                state["sampled_peak_gpu_mib"] = peak
            else:
                code = child.wait()
        write_state(status, {
            **state, "status": "complete" if code == 0 else "failed", "exit_code": code, "finished": utc_now(),
        })
        if code:
            raise RuntimeError(f"{name} exited {code}. See {log}.")

    if gpu is None:
        execute("")
    else:
        with lock(RUN / "locks" / f"gpu{gpu}.lock"):
            execute(gpu_uuid(gpu, wait=True))
    return log


def input_args(source: Path) -> list[str]:
    info = read_json(source / "data_info.json")
    return ["--source-run-dir", str(source), "--sc-path", info["sc_h5ad"], "--spatial-path", info["spatial_h5ad"]]


def calibration_dir(dataset: str, fold: int, source: Path, target: Path) -> Path:
    output = RUN / "calibration" / dataset / f"fold{fold}"
    with lock(output.with_suffix(".lock")):
        if (output / "calibration.json").is_file() and (output / "source_observed_test.npy").is_file():
            return output
        if output.exists():
            raise RuntimeError(f"Incomplete calibration already exists at {output}.")
        staging = output.with_name(f".{output.name}_{time.time_ns()}")
        logged(
            f"calibration/{dataset}/fold{fold}", [
                sys.executable, "-Bu", str(CODE / "prepare_observed_calibration.py"),
                *input_args(source), "--target-run-dir", str(target), "--fold", str(fold),
                "--calibration-method", "translation", "--seed", "1212", "--device", "cpu",
                "--output-dir", str(staging),
            ],
        )
        if not (staging / "calibration.json").is_file() or not (staging / "source_observed_test.npy").is_file():
            raise RuntimeError(f"Calibration in {staging} did not produce its expected files.")
        staging.rename(output)
    return output


def evaluate_fold(
    name: str, source: Path, targets: list[Path], fold: int, calibration: Path, output: Path,
    settings: dict, gpu: int, *, allow_failed: bool = False, resume_spots: Path | None = None,
) -> None:
    if (output / "summary.json").is_file() and (output / "translation_diagnostics.json").is_file():
        return
    if resume_spots is None:
        if output.exists():
            raise RuntimeError(f"Output is incomplete at {output}.")
        staging = output.with_name(f".{output.name}_{time.time_ns()}")
        entry = CODE / "experiment_b.py"
    else:
        staging = output
        entry = CODE / "experiment_b_resumable.py"
    command = [sys.executable, "-Bu", str(entry), "evaluate", *input_args(source), "--fold", str(fold)]
    for target in targets:
        command.extend(("--target-run-dir", str(target)))
    for flag, value in settings.items():
        command.extend((f"--{flag}", str(value)))
    command.extend(("--calibration-dir", str(calibration), "--calibration-method", "translation", "--translation-diagnostics"))
    if allow_failed:
        command.append("--allow-failed-performance")
    logged(f"{name}/precheck", [*command, "--check-only"])
    if resume_spots is not None:
        command.extend(("--resume-spots", str(resume_spots)))
    logged(f"{name}/evaluate", [*command, "--device", "cuda:0", "--output-dir", str(staging)], gpu=gpu)
    if not (staging / "summary.json").is_file() or not (staging / "translation_diagnostics.json").is_file():
        raise RuntimeError(f"Evaluation in {staging} did not produce its expected summaries.")
    if staging != output:
        staging.rename(output)


def verify_local_pair(dataset: str) -> None:
    paths = [diagnostic_dir(dataset, method) / "summary.json" for method in ("source_flow", "stdiff")]
    if not all(path.is_file() for path in paths):
        return
    keys = ("data_hashes", "missing_genes", "target_split", "evaluated_spot_indices", "calibration")
    flow, stdiff = map(read_json, paths)
    differences = [key for key in keys if flow[key] != stdiff[key]]
    paired = {
        "status": "mismatch" if differences else "matched", "differences": differences,
        "evaluated_spots": len(flow["evaluated_spot_indices"]),
        "selected_delta": flow["calibration"]["selected_delta"],
        "summaries": [str(path) for path in paths],
    }
    write_state(paths[0].parents[1] / f"{dataset}_pair.json", paired)
    if differences:
        raise ValueError(f"Diagnostic pairing differs across models for {dataset}: {differences}.")


def run_diagnostic(dataset: str, method: str, gpu: int) -> str:
    fold, seed = 1, SEEDS[0]
    name = f"diagnostics/{dataset}_{method}"
    status = RUN / "state" / name / "job.json"
    with lock(status.with_suffix(".lock")):
        output = diagnostic_dir(dataset, method)
        if (output / "summary.json").is_file() and (output / "translation_diagnostics.json").is_file():
            verify_local_pair(dataset)
            return "complete"
        write_state(status, {"status": "running", "gpu": gpu, "started": utc_now()})
        try:
            training = train_one(dataset, method, fold, seed, gpu)
            if training == "failed":
                raise RuntimeError("Seed 1212 target training failed.")
            allow_failed = dataset == "dataset15" and method == "source_flow"
            if training == "gate_failed" and not allow_failed:
                write_state(status, {"status": "gate_failed", "gpu": gpu, "finished": utc_now()})
                return "gate_failed"
            source, target = source_dir(dataset, method, fold), target_dir(dataset, method, fold, seed)
            cal = calibration_dir(dataset, fold, source, target)
            evaluate_fold(name, source, [target], fold, cal, output, DIAGNOSTIC, gpu, allow_failed=allow_failed)
            verify_local_pair(dataset)
        except Exception as error:
            write_state(status, {"status": "failed", "gpu": gpu, "finished": utc_now(), "error": str(error)})
            raise
        write_state(status, {"status": "complete", "gpu": gpu, "finished": utc_now(), "output": str(output)})
        return "complete"


def launch_diagnostics(profile: str) -> None:
    with lock(RUN / "locks" / "launch_diagnostics.lock"):
        for gpu, (dataset, method) in enumerate(PROFILE_STARTS[profile]):
            state = RUN / "state" / f"diagnostic_gpu{gpu}.json"
            if state.is_file():
                print(json.dumps(read_json(state)))
                continue
            log = RUN / "logs" / f"diagnostic_gpu{gpu}.log"
            with log.open("a", encoding="utf-8") as handle:
                child = subprocess.Popen(
                    [
                        sys.executable, "-Bu", str(Path(__file__).resolve()), "diagnostic",
                        "--dataset", dataset, "--method", method, "--gpu", str(gpu),
                    ],
                    cwd=project_dir(), stdin=subprocess.DEVNULL, stdout=handle,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            launch = {
                "dataset": dataset, "method": method, "gpu": gpu, "pid": child.pid,
                "started": utc_now(), "log": str(log),
            }
            write_state(state, launch)
            print(json.dumps(launch))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("launch-diagnostics")
    launch.add_argument("--profile", required=True, choices=PROFILE_STARTS)
    diag = sub.add_parser("diagnostic")
    diag.add_argument("--dataset", required=True, choices=DATASETS)
    diag.add_argument("--method", required=True, choices=("source_flow", "stdiff"))
    diag.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "launch-diagnostics":
        launch_diagnostics(args.profile)
    else:
        print(run_diagnostic(args.dataset, args.method, args.gpu))


if __name__ == "__main__":
    main()
