"""Launch and track the paired Experiment B runs in a dedicated result directory."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CODE = Path(__file__).resolve().parent
RUN = CODE.parent
PROFILE_STARTS = {
    "24GB": (("dataset2", "source_flow"), ("dataset2", "stdiff")),
    "48G": (("dataset11", "source_flow"), ("dataset15", "source_flow")),
}
DATASETS = ("dataset2", "dataset3", "dataset6", "dataset7", "dataset8", "dataset11", "dataset15")
SEEDS = (1212, 1213, 1214)
FOLDS = (1, 2, 3, 4, 5)


def project_dir() -> Path:
    if CODE.name != "code" or RUN.parent.name != "experiment_b" or RUN.parent.parent.name != "results":
        raise RuntimeError("Place this script in results/experiment_b/<run>/code before running it.")
    return RUN.parent.parent.parent


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def lock(path: Path, *, blocking: bool = True):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_dir(dataset: str, method: str) -> Path:
    return RUN / "runs" / f"{dataset}_{method}_seed0"


def source_dir(dataset: str, method: str, fold: int) -> Path:
    results = project_dir() / "results"
    if method == "source_flow":
        return results / "flow_evaluation_full_test_missing_only" / "source_flow" / f"{dataset}_seed0_fold{fold}"
    return results / "stdiff" / f"{dataset}_gene_b128_seed0"


def target_dir(dataset: str, method: str, fold: int, seed: int) -> Path:
    return job_dir(dataset, method) / "target_folds" / f"fold{fold}" / f"model{seed}"


def gpu_uuid(index: int, *, wait: bool = False) -> str:
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    while True:
        applications = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not applications:
            return uuid
        if not wait:
            raise RuntimeError(f"GPU {index} has active compute processes.")
        time.sleep(60)


def training_command(dataset: str, method: str, fold: int, seed: int) -> list[str]:
    source = source_dir(dataset, method, fold)
    experiment = read_json(source / "experiment.json")
    info = read_json(source / "data_info.json")
    if (
        experiment["dataset"] != dataset
        or experiment["method"] != method
        or experiment.get("training_domain", "source") != "source"
        or experiment["settings"]["split_seed"] != 0
        or not (source / "checkpoints" / f"fold_{fold:02d}.pt").is_file()
        or any(not Path(info[key]).is_file() for key in ("sc_h5ad", "spatial_h5ad"))
    ):
        raise ValueError(f"Incompatible or incomplete source run at {source}.")
    output = target_dir(dataset, method, fold, seed)
    common = [
        "--training-domain", "target", "--sc-path", info["sc_h5ad"],
        "--spatial-path", info["spatial_h5ad"], "--device", "cuda:0",
        "--fold", str(fold), "--model-seed", str(seed), "--output-dir", str(output),
    ]
    if method == "stdiff":
        command = ["training.py", "--method", "stdiff", "--source-run-dir", str(source), "--no-plots"]
        if (output / "experiment.json").is_file():
            command.append("--allow-existing")
    else:
        settings, model = experiment["settings"], experiment["model"]
        if model.get("flow_mode") != "missing-only":
            raise ValueError(f"Expected a missing-only source Flow at {source}.")
        command = ["source_flow_training.py", "--dataset", dataset, "--checkpoint-every", "100"]
        options = {
            "flow-mode": model["flow_mode"], "hidden-size": model["hidden_size"],
            "depth": model["depth"], "heads": model["num_heads"], "mlp-ratio": model["mlp_ratio"],
            "time-embedding-scale": model["time_embedding_scale"],
            "batch-size": settings["batch_size"], "epochs": settings["epochs"],
            "learning-rate": settings["learning_rate"], "n-splits": settings["n_splits"],
            "split-seed": settings["split_seed"], "validation-batch-size": settings["validation_batch_size"],
            "validation-num-noise-samples": settings["validation_num_noise_samples"],
            "validation-ode-steps": settings["validation_ode_steps"],
            "early-stopping-patience": settings.get("early_stopping_patience", 0),
            "early-stopping-min-delta": settings.get("early_stopping_min_delta", 0.0),
            "max-validation-relative-mse": settings["max_validation_relative_mse"],
            "min-validation-spcc": settings["min_validation_spcc"],
            "amp": settings.get("amp_mode", "auto"), "validation-max-samples": info["spatial_shape_raw"][0],
        }
        for flag, value in options.items():
            command.extend((f"--{flag}", str(value)))
        for setting, flag in (("compile_model", "--torch-compile"), ("deterministic", "--deterministic")):
            if settings.get(setting):
                command.append(flag)
        if (output / "experiment.json").is_file():
            command.append("--resume")
    return [sys.executable, "-Bu", str(CODE / command[0]), *command[1:], *common]


def execution_env(device: str) -> dict[str, str]:
    return {
        **os.environ, "CUDA_VISIBLE_DEVICES": device, "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TQDM_MININTERVAL": "15",
    }


def train_one(dataset: str, method: str, fold: int, seed: int, gpu: int) -> str:
    run = target_dir(dataset, method, fold, seed)
    state_file = run.parent / f"model{seed}.json"
    with lock(state_file.with_suffix(".lock")):
        state = read_json(state_file) if state_file.is_file() else {}
        checkpoint = run / "checkpoints" / f"fold_{fold:02d}.pt"
        if state.get("status") in {"complete", "gate_failed"} and checkpoint.is_file():
            return state["status"]
        command = training_command(dataset, method, fold, seed)
        log_dir = RUN / "logs" / "training" / f"{dataset}_{method}"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f"fold{fold}_seed{seed}_{time.time_ns()}.log"
        with lock(RUN / "locks" / f"gpu{gpu}.lock", blocking=False):
            device = gpu_uuid(gpu, wait=True)
            with log.open("x", encoding="utf-8") as handle:
                child = subprocess.Popen(
                    command, cwd=project_dir(), env=execution_env(device), stdin=subprocess.DEVNULL,
                    stdout=handle, stderr=subprocess.STDOUT,
                )
                state = {
                    "status": "running", "gpu": gpu, "pid": child.pid, "started": utc_now(),
                    "log": str(log), "command": command, "checkpoint": str(checkpoint),
                }
                write_state(state_file, state)
                code = child.wait()
        status = "complete" if code == 0 and checkpoint.is_file() else "failed"
        if method in ("source_flow", "stdiff") and checkpoint.is_file():
            performance_file = run / "target_validation_performance.json"
            if performance_file.is_file():
                performance = read_json(performance_file).get(f"fold_{fold:02d}", {})
                if performance.get("passed") is False:
                    status = "gate_failed"
                state["performance"] = {
                    key: performance.get(key) for key in ("passed", "relative_mse", "median_SPCC", "validation_cfm_loss", "validation_loss")
                }
        write_state(state_file, {**state, "status": status, "exit_code": code, "finished": utc_now()})
        return status


def launch_initial(profile: str) -> None:
    with lock(RUN / "locks" / "launch_initial.lock", blocking=False):
        for gpu, (dataset, method) in enumerate(PROFILE_STARTS[profile]):
            launch_file = RUN / "state" / f"initial_gpu{gpu}.json"
            if launch_file.is_file():
                print(json.dumps(read_json(launch_file)))
                continue
            gpu_uuid(gpu)
            training_command(dataset, method, 1, SEEDS[0])
            log = RUN / "logs" / f"initial_gpu{gpu}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-Bu", str(Path(__file__).resolve()), "train-one",
                "--dataset", dataset, "--method", method, "--fold", "1",
                "--seed", str(SEEDS[0]), "--gpu", str(gpu),
            ]
            with log.open("a", encoding="utf-8") as handle:
                child = subprocess.Popen(
                    command, cwd=project_dir(), stdin=subprocess.DEVNULL,
                    stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                )
            state = {
                "dataset": dataset, "method": method, "fold": 1, "seed": SEEDS[0],
                "gpu": gpu, "pid": child.pid, "started": utc_now(), "log": str(log),
            }
            write_state(launch_file, state)
            print(json.dumps(state))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("launch-initial")
    launch.add_argument("--profile", required=True, choices=PROFILE_STARTS)
    train = sub.add_parser("train-one")
    train.add_argument("--dataset", required=True, choices=DATASETS)
    train.add_argument("--method", required=True, choices=("source_flow", "stdiff"))
    train.add_argument("--fold", required=True, type=int, choices=FOLDS)
    train.add_argument("--seed", required=True, type=int, choices=SEEDS)
    train.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "launch-initial":
        launch_initial(args.profile)
    else:
        status = train_one(args.dataset, args.method, args.fold, args.seed, args.gpu)
        print(f"{args.dataset} {args.method} fold {args.fold} seed {args.seed}: {status}")
        if status == "failed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
