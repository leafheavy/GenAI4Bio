"""Experiment B: paired held-out path risks and completion scores for Flow or stDiff."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from calibration_method import CALIBRATION_METHODS, SharedTranslation, calibration_filename, read_selected_calibration
from flow_path_comparison import (
    _calibration_metadata, _compare_time, _evaluation_plan, _load_pairs,
    _paired_run_dirs, _path_samples, _spot_inputs,
)
from metric import fixed_rbf_mmd_squared, score_completion, unit_expression
from random_re_masking import build_masked_condition
from snapshot_path import compare_snapshots
from source_flow import TARGET_HELD_OUT_SPOTS, source_flow_architecture, source_flow_mode, target_spot_partitions
from utils import ensure_output_dir, environment_snapshot, load_json, resolve_device, save_json, sha256_file


METRICS = ("MSE", "SPCC", "SSIM", "RMSE", "JS")
TRANSLATION_ARMS = ("baseline", "input_only", "output_only", "full_translation")
PRECLIP_TOLERANCE = 1e-6
RISK_COLUMNS = (
    "L_path_base", "L_path_calibrated", "G_dyn",
    "L_path_base_per_gene", "L_path_calibrated_per_gene", "G_dyn_per_gene",
    "alignment", "movement_cost", "w2_sq_base_per_gene", "w2_sq_cal_per_gene",
    "weak_rms_base", "weak_rms_cal", "weak_rms_target",
)


@dataclass(frozen=True)
class StDiffPathSource:
    sampler: torch.nn.Module
    target_expression: torch.Tensor
    observed_mask: torch.Tensor
    missing_mask: torch.Tensor
    genes: tuple[str, ...]
    spot_names: tuple[str, ...]
    checkpoint: dict


def _stdiff_model(checkpoint, config, device):
    from model import build_model

    model = build_model("stdiff", **config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def load_stdiff_source(args, device):
    from Dataloader import load_paired_h5ad, preprocess_pair
    from stdiff_protocol import load_stdiff_checkpoint, read_stdiff_metadata

    source_dir = Path(args.source_run_dir).expanduser().resolve()
    metadata = read_stdiff_metadata(source_dir, "source")
    checkpoint, source_config = load_stdiff_checkpoint(metadata, args.fold)
    source_model = _stdiff_model(checkpoint, source_config, device)
    source_info = metadata.data_info
    sc_path = Path(args.sc_path or source_info["sc_h5ad"])
    st_path = Path(args.spatial_path or source_info["spatial_h5ad"])
    if sha256_file(sc_path) != source_info["sc_sha256"] or sha256_file(st_path) != source_info["spatial_sha256"]:
        raise ValueError("H5AD files differ from the stDiff training inputs.")
    sc, st = load_paired_h5ad(sc_path, st_path)
    prepared = preprocess_pair(
        sc, st, method="stdiff", preprocessing=metadata.experiment["preprocessing"],
    )
    if prepared.genes.tolist() != source_info["genes"]:
        raise ValueError("Gene order differs from the stDiff training inputs.")
    observed = torch.as_tensor(checkpoint["mask"], dtype=torch.bool)
    source = StDiffPathSource(
        source_model, torch.from_numpy(prepared.spatial_array * 2 - 1).to(device),
        observed, ~observed, tuple(prepared.genes.tolist()), tuple(str(name) for name in st.obs_names),
        {**checkpoint, "preprocessing": metadata.experiment["preprocessing"], "model_config": source_config},
    )
    # Keep the fold metadata and model only after loading its weights.
    for key in ("model_state_dict", "optimizer_state_dict"):
        source.checkpoint.pop(key, None)
    return source, metadata


def _load_stdiff_pairs(args, device):
    from stdiff_protocol import load_stdiff_checkpoint, read_stdiff_metadata, validate_stdiff_reference

    _, target_dirs = _paired_run_dirs(args)
    source, metadata = load_stdiff_source(args, device)
    source_config = source.checkpoint["model_config"]
    for root in target_dirs:
        target_metadata = read_stdiff_metadata(root, "target")
        target, config = load_stdiff_checkpoint(target_metadata, args.fold)
        validate_stdiff_reference(metadata, target_metadata, source_config, config)
        target_model = _stdiff_model(target, config, device)
        yield source, target_model, target, None, root, target["training_settings"]["model_seed"]


def _load_references(args, method, experiment, info, device):
    from source_flow_training import validate_heldout_target_split

    source_dir, _ = _paired_run_dirs(args)
    folds = load_json(source_dir / "gene_folds.json")
    record = next((item for item in folds if item["fold"] == args.fold), None)
    if record is None:
        raise ValueError(f"Source training run lacks gene fold {args.fold}.")
    split_seed = experiment["settings"]["split_seed"]
    pairs = _load_pairs(args, device) if method == "source_flow" else _load_stdiff_pairs(args, device)
    references, target_runs, partitions, training_contract = {}, [], None, None
    for source, sampler, checkpoint, _, root, seed in pairs:
        target_experiment = load_json(root / "experiment.json")
        target_info = load_json(root / "data_info.json")
        if (
            any(info[key] != target_info[key] for key in ("sc_sha256", "spatial_sha256", "genes"))
            or load_json(root / "gene_folds.json") != folds
            or target_experiment["settings"].get("model_seed") != seed
            or not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed in references
        ):
            raise ValueError(f"Incompatible data, gene folds or training seed in target run {root}.")
        for saved, run_experiment in ((source.checkpoint, experiment), (checkpoint, target_experiment)):
            run_settings, saved_settings = run_experiment["settings"], saved.get("training_settings", {})
            if (
                saved.get("fold") != args.fold
                or not np.array_equal(saved.get("test_indices"), record["test_indices"])
                or list(saved.get("test_genes", ())) != record["test_genes"]
                or saved_settings.get("split_seed") != split_seed
                or saved_settings.get("model_seed") != run_settings["model_seed"]
                or any(saved_settings[key] != run_settings[key] for key in saved_settings.keys() & run_settings.keys()
                       if key not in ("show_progress", "make_plots", "num_workers", "fail_on_performance"))
            ):
                raise ValueError("Checkpoint gene fold, training seed or settings disagree with its run metadata.")
            if not args.allow_failed_performance:
                if method == "stdiff":
                    from stdiff_protocol import require_stdiff_performance
                    require_stdiff_performance(saved, args.evaluation_samples)
                else:
                    domain = saved.get("training_domain", "source")
                    gate = saved["source_performance" if domain == "source" else "target_validation_performance"]
                    if gate["num_noise_samples"] != args.evaluation_samples or gate["ode_steps"] != args.ode_steps:
                        raise ValueError("Flow validation and evaluation sampling budgets differ.")
            if method == "source_flow":
                config = run_experiment["model"].copy()
                config.setdefault("architecture", saved["model_config"]["architecture"])
                config.update(architecture=source_flow_architecture(config), flow_mode=source_flow_mode(config))
                domain = run_experiment.get("training_domain", "source")
                selection = saved.get("checkpoint_selection", run_experiment.get("algorithm_notes", {}).get("checkpoint_selection"))
                expected_selection = f"best_{domain}_validation_loss"
                if saved["model_config"] != config or (selection is not None and selection != expected_selection):
                    raise ValueError("Flow model configuration or checkpoint selection disagrees with its run metadata.")
                if domain == "target" and selection != expected_selection:
                    raise ValueError("A supervised target Flow must use validation-based checkpoint selection.")
        target_partitions = validate_heldout_target_split(
            checkpoint, target_experiment, len(source.spot_names), split_seed=split_seed,
        )
        sorted_partitions = [np.sort(indices).tolist() for indices in target_partitions]
        target_settings = {
            key: value for key, value in target_experiment["settings"].items()
            if key not in ("model_seed", "show_progress", "make_plots", "num_workers", "fail_on_performance")
        }
        if partitions is not None and (partitions != sorted_partitions or training_contract != target_settings):
            raise ValueError("Target model seeds must share their ST split and training configuration.")
        partitions, training_contract = sorted_partitions, target_settings
        references[seed] = sampler
        target_runs.append({
            "model_seed": seed, "run_dir": str(root),
            "checkpoint_sha256": sha256_file(root / "checkpoints" / f"fold_{args.fold:02d}.pt"),
        })
    return source, references, sorted(target_runs, key=lambda item: item["model_seed"]), partitions


def _selected_calibration(args, source, partitions):
    file_method, metadata, method_name, definition = _calibration_metadata(
        args, source, np.asarray(partitions[-1]), TARGET_HELD_OUT_SPOTS,
    )
    if metadata.get("target_spot_protocol") != TARGET_HELD_OUT_SPOTS:
        raise ValueError("Experiment B requires calibration fitted and selected on held-out ST partitions.")
    actual = target_spot_partitions({
        "target_spot_protocol": TARGET_HELD_OUT_SPOTS,
        "train_indices": metadata.get("target_train_indices"),
        "validation_indices": metadata.get("target_validation_indices"),
        "target_transfer_spot_indices": metadata.get("target_test_indices"),
    }, len(source.spot_names))
    if [np.sort(indices).tolist() for indices in actual] != partitions:
        raise ValueError("Calibration and target training use different ST partitions.")
    adapter, parameters = read_selected_calibration(definition, metadata, getattr(args, "translation_alpha", 1.0))
    path = Path(args.calibration_dir).expanduser().resolve() / calibration_filename("calibration.json", file_method)
    report = {
        "method": method_name, "file": str(path), "sha256": sha256_file(path),
        "seed": metadata["seed"], "max_fit_rows": metadata["max_fit_rows"], **parameters,
    }
    return adapter, report


def _stdiff_snapshots(args, model, scheduler, condition, source, spot, steps, device, calibration=None):
    from Dataloader import get_data_loader
    from inference import sample_stdiff

    missing = source.missing_mask.to(device)
    if calibration is not None:
        condition = condition.clone()
        condition[~missing] = calibration.inverse_condition(condition[~missing])
    if not torch.isfinite(condition).all():
        raise FloatingPointError("stDiff received nonfinite calibrated conditions.")
    draws = args.fit_samples + args.evaluation_samples
    values = condition.cpu().numpy()[None, :].repeat(draws, axis=0)
    # The condition is fixed throughout the reverse chain. Collate and transfer it only once.
    loader = get_data_loader(values, values, batch_size=args.batch_size, is_shuffle=False)
    batches = tuple((x, c.to(device)) for x, c in loader)
    seed = int(np.random.SeedSequence([args.seed, int(spot)]).generate_state(1, dtype=np.uint64)[0])
    wanted = set(steps)
    snapshots = []

    def capture(completed_steps, states):
        if completed_steps in wanted:
            values = states[:, missing].cpu().numpy()
            if calibration is not None:
                transform = getattr(calibration, "forward_missing", None) or calibration.forward_condition
                values = transform(values)
            snapshots.append(values)

    sample_stdiff(
        model, batches, scheduler, mask=source.observed_mask.numpy(), ground_truth=values,
        device=device, num_steps=scheduler.num_timesteps, sample_shape=values.shape,
        show_progress=False, generator=torch.Generator(device=device).manual_seed(seed),
        snapshot_callback=capture,
    )
    return np.stack(snapshots)


def _flow_time_scores(args, base, calibrated, target, times, waves, probes):
    rows = []
    for i, time in enumerate(times):
        scores = _compare_time(
            base[0][i], base[1][i], target[0][i], target[1][i],
            args.fit_samples, waves, probes, args.ridge,
            calibrated_source=(calibrated[0][i], calibrated[1][i]),
        )
        rows.append({
            "time": time, "time_weight": 1 / len(times),
            "L_path_base": scores["half_squared_velocity_gap"],
            "L_path_calibrated": scores["calibrated_half_squared_velocity_gap"],
            "G_dyn": scores["half_squared_velocity_gap_reduction"],
            "alignment": scores["calibration_alignment"], "movement_cost": scores["calibration_movement_cost"],
            "w2_sq_base_per_gene": scores["w2_squared_per_gene"],
            "w2_sq_cal_per_gene": scores["calibrated_w2_squared_per_gene"],
            "weak_rms_base": scores["source_weak_residual_rms"],
            "weak_rms_cal": scores["calibrated_source_weak_residual_rms"],
            "weak_rms_target": scores["target_weak_residual_rms"],
        })
    return rows


def _snapshot_time_scores(args, base, calibrated, target, times, waves, probes):
    _, intervals = compare_snapshots(
        times, base, calibrated, target, fit_draws=args.fit_samples, ridge=args.ridge,
        waves=waves, probe_waves=probes,
    )
    rows = []
    for row in intervals:
        row["time"] = (row["start"] + row["end"]) / 2
        row["time_weight"] = row["end"] - row["start"]
        row["L_path_base"] = row.pop("path_base")
        row["L_path_calibrated"] = row.pop("path_cal")
        row["G_dyn"] = row.pop("path_gain")
        rows.append(row)
    return rows


def _endpoint_scores(truth, predictions, genes):
    bounded = unit_expression(np.stack(predictions))
    _, scores = score_completion(truth, bounded, genes=genes)
    scores.insert(0, "MSE", np.mean((bounded - truth) ** 2, axis=0))
    return scores


def _paired_completion(base: pd.DataFrame, calibrated: pd.DataFrame):
    """Use the same finite genes for both means and their calibrated-minus-base change."""
    table, summary = pd.DataFrame(index=base.index), {}
    for metric in METRICS:
        before, after = base[metric], calibrated[metric]
        valid = np.isfinite(before) & np.isfinite(after)
        delta = (after - before).where(valid)
        table[f"{metric}_base"] = before
        table[f"{metric}_calibrated"] = after
        table[f"{metric}_delta"] = delta
        summary[metric] = {
            "base_mean": float(before[valid].mean()) if valid.any() else None,
            "calibrated_mean": float(after[valid].mean()) if valid.any() else None,
            "delta": float(delta[valid].mean()) if valid.any() else None,
            "paired_genes": int(valid.sum()),
        }
    return table, summary


def _translation_endpoint_arms(base, calibrated, delta):
    """Recover the two ablations from pre-clipping endpoints at the same draws."""
    return {
        "baseline": base,
        "input_only": calibrated - delta,
        "output_only": base + delta,
        "full_translation": calibrated,
    }


def _outside_model_range_fraction(predictions):
    values = np.asarray(predictions)
    # Reversing a float32 translation can move an exact boundary by a few ulps.
    return float(np.mean(np.abs(values) > 1.0 + PRECLIP_TOLERANCE))


def _translation_completion(truth, genes, endpoints, existing_scores=None):
    scores = {} if existing_scores is None else existing_scores.copy()
    for arm, predictions in endpoints.items():
        if arm not in scores:
            scores[arm] = _endpoint_scores(truth, predictions, genes)
    return {
        arm: {
            "preclip_outside_fraction": _outside_model_range_fraction(endpoints[arm]),
            "paired_completion": _paired_completion(scores["baseline"], scores[arm])[1],
        }
        for arm in TRANSLATION_ARMS
    }


def _load_translation_test_observations(calibration_file):
    path = Path(calibration_file)
    metadata = load_json(path)
    observed = np.load(path.with_name("source_observed_test.npy"), allow_pickle=False)
    bandwidth = float(metadata["mmd_bandwidth"])
    shape = (len(metadata["source_test_indices"]), len(metadata["observed_genes"]))
    if observed.shape != shape or not np.isfinite(observed).all() or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Invalid held-out source observations or bandwidth in prepared Translation calibration.")
    return observed, bandwidth


def _translation_observed_diagnostics(source, spots, source_observed, bandwidth, delta):
    expression = source.target_expression
    target_observed = expression[spots.tolist()][:, source.observed_mask.to(expression.device)].cpu().numpy()
    base = fixed_rbf_mmd_squared(source_observed, target_observed, bandwidth=bandwidth)
    calibrated = (
        fixed_rbf_mmd_squared(source_observed + delta, target_observed, bandwidth=bandwidth) if delta else base
    )
    return {
        "observed_test_mmd_squared": {
            "partition": "held_out_source_and_evaluated_held_out_target",
            "bandwidth": bandwidth, "source_rows": len(source_observed), "target_spots": len(target_observed),
            "base": base, "calibrated": calibrated, "delta": calibrated - base,
        },
        "observed_test_input_outside_model_range_fraction": {
            "baseline": _outside_model_range_fraction(target_observed),
            "inverse_translation": _outside_model_range_fraction(target_observed - delta),
        },
    }


def _path_summary(by_seed: pd.DataFrame) -> dict:
    return {
        column: {"mean": float(by_seed[column].mean()),
                 "sample_std": float(by_seed[column].std(ddof=1)) if len(by_seed) > 1 else None}
        for column in RISK_COLUMNS
    }


@contextmanager
def _atomic_resume_file(path):
    stream = NamedTemporaryFile(dir=path.parent, prefix=".spot-resume-pending-", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class _SpotResume:
    """A locked, ordered prefix of fully evaluated spots for one fold."""

    def __init__(self, directory, run_metadata, *, group_key="target_seed"):
        self.directory = directory
        self.run_metadata = run_metadata
        self.group_key = group_key

    def lock(self):
        from filelock import FileLock

        self.directory.mkdir(parents=True, exist_ok=True)
        return FileLock(self.directory / ".lock", timeout=0)

    def prepare(self, spots, times, references, endpoint_names, dimensions, num_times):
        self.endpoint_names = tuple(endpoint_names)
        self.dimensions = dimensions
        self.seed_order = [seed for seed in references for _ in range(num_times)]
        self.paths = [self.directory / f"spot-{i:08d}.npz" for i in range(len(spots))]
        manifest = {
            **self.run_metadata, "cache_version": 1, "spots": spots.tolist(), "time_grid": times,
            "target_seed_order": list(references), "endpoint_names": list(self.endpoint_names),
            "missing_dimensions": dimensions,
        }
        encoded = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        self.signature = hashlib.sha256(encoded).hexdigest()
        stored = sorted(self.directory.glob("spot-*.npz"))
        self.completed = len(stored)
        if stored != self.paths[:self.completed]:
            raise ValueError(f"Spot resume files must form an ordered prefix in {self.directory}.")
        path = self.directory / "manifest.json"
        if path.exists():
            previous = load_json(path)
            if previous != manifest:
                changed = sorted(key for key in previous.keys() | manifest.keys() if previous.get(key) != manifest.get(key))
                raise ValueError(f"Spot resume metadata differs in {', '.join(changed)} in {self.directory}.")
        elif self.completed:
            raise ValueError(f"Spot resume files in {self.directory} require their manifest.json.")
        else:
            with _atomic_resume_file(path) as stream:
                stream.write(encoded + b"\n")
        for path in self.directory.glob(".spot-resume-pending-*"):
            if path.is_file():
                path.unlink()

    def read(self, position, spot, spot_name):
        if position >= self.completed:
            return None
        path = self.paths[position]
        with np.load(path, allow_pickle=False) as record:
            if set(record.files) != {"metadata", *self.endpoint_names}:
                raise ValueError(f"Unexpected saved endpoint fields in {path}.")
            metadata = json.loads(record["metadata"].item())
            endpoints = {name: record[name] for name in self.endpoint_names}
        rows = metadata["rows"]
        if (
            metadata["signature"] != self.signature or metadata["spot_index"] != spot
            or [row[self.group_key] for row in rows] != self.seed_order
            or any(row["spot_index"] != spot or row["spot"] != spot_name for row in rows)
            or any(
                values.shape != (self.dimensions,) or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all()
                for values in endpoints.values()
            )
        ):
            raise ValueError(f"Spot resume record {path} does not match the evaluated spot or fold.")
        return rows, endpoints

    def save(self, position, spot, rows, endpoints):
        metadata = json.dumps({"signature": self.signature, "spot_index": int(spot), "rows": rows}, allow_nan=False)
        with _atomic_resume_file(self.paths[position]) as stream:
            np.savez(stream, metadata=metadata, **endpoints)
        self.completed += 1

    def clear_endpoints(self):
        for path in self.paths:
            path.unlink()


def _resume_runtime(method, device):
    entrypoint = Path(__file__).resolve()
    root = entrypoint.parent
    modules = (
        "Dataloader.py", "calibration_method.py", "flow_path_comparison.py",
        "gene_attention/model.py", "inference.py", "metric.py", "model.py", "model_original.py",
        "random_re_masking.py", "snapshot_path.py", "source_flow.py", "source_flow_training.py",
        "stdiff_protocol.py", "utils.py",
    )
    software = environment_snapshot()
    for name in (("h5py", "torchdiffeq") if method == "source_flow" else ("h5py",)):
        try:
            software["packages"][name] = version(name)
        except PackageNotFoundError:
            software["packages"][name] = "not-installed"
    return {
        "software": software,
        "device": str(device), "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_threads": torch.get_num_threads(),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "code_hashes": {"entrypoint": sha256_file(entrypoint), **{name: sha256_file(root / name) for name in modules}},
    }


def path_sampling_plan(args, source, test_indices, method, device):
    """Share the same time grid, noise stream, sampler and risk estimator across experiments."""
    dimensions = int(source.missing_mask.sum())
    spots, waves, probes, times = _evaluation_plan(args, np.asarray(test_indices), dimensions)
    if method == "stdiff":
        from model import build_noise_scheduler

        n_steps = source.checkpoint["training_settings"]["diffusion_steps"]
        if args.num_times > n_steps:
            raise ValueError("The stDiff snapshot interval count cannot exceed its reverse-step count.")
        steps = np.rint(np.linspace(0, n_steps, args.num_times + 1)).astype(int)
        times = (steps / n_steps).tolist()
        scheduler = build_noise_scheduler("stdiff", n_steps)
        conditions = build_masked_condition(source.target_expression[spots.tolist()], source.observed_mask)
        inputs = ((spot, condition, None) for spot, condition in zip(spots, conditions))

        def draw(spot, condition, noise, model, calibration=None):
            path = _stdiff_snapshots(args, model, scheduler, condition, source, spot, steps, device, calibration)
            return path, path[-1]

        compare = _snapshot_time_scores
    else:
        inputs = _spot_inputs(args, source, spots)
        missing = source.missing_mask.to(device)

        def draw(spot, condition, noise, model, calibration=None):
            states, velocity, endpoint = _path_samples(
                model, condition, missing, noise, times, args.batch_size,
                calibration=calibration, include_endpoint=True,
            )
            return (states, velocity), endpoint

        compare = _flow_time_scores
    return spots, times, inputs, draw, partial(compare, args, times=times, waves=waves, probes=probes)


def _evaluate_paths(args, source, references, partitions, method, adapter, device, *,
                    translation_diagnostics=False, resume=None, reference_adapter=None, sample_cache=None):
    dimensions = int(source.missing_mask.sum())
    spots, times, inputs, draw, compare = path_sampling_plan(args, source, partitions[-1], method, device)
    target_names = {seed: f"target_{seed}" for seed in references}
    mean_ablations = ("input_only", "output_only")
    endpoints = {name: [] for name in ("baseline", "calibrated", *target_names.values())}
    if translation_diagnostics:
        if adapter is not None and not isinstance(adapter, SharedTranslation):
            raise ValueError("Endpoint ablations require a shared Translation calibration.")
        delta = 0.0 if adapter is None else adapter.effective_delta
        endpoints.update({f"first_{arm}": [] for arm in TRANSLATION_ARMS})
        endpoints.update({f"mean_{arm}": [] for arm in mean_ablations})

    def evaluation_draws(draws):
        return draws[args.fit_samples:]

    def endpoint_mean(draws):
        return evaluation_draws(draws).mean(axis=0, dtype=np.float64)

    def evaluate_spot(spot, condition, noise):
        sample = partial(draw, spot, condition, noise)
        if sample_cache is not None:
            raw_sample = sample

            def sample(model, calibration=None):
                return sample_cache(spot, model, calibration, raw_sample)

        base, base_draws = sample(source.sampler)
        predictions = {"baseline": endpoint_mean(base_draws)}
        if adapter is None:
            calibrated, calibrated_draws = base, base_draws
        else:
            calibrated, calibrated_draws = sample(source.sampler, adapter)
        predictions["calibrated"] = endpoint_mean(calibrated_draws)
        if translation_diagnostics:
            arms = _translation_endpoint_arms(evaluation_draws(base_draws), evaluation_draws(calibrated_draws), delta)
            for arm, draws in arms.items():
                predictions[f"first_{arm}"] = draws[0].copy()
                if arm in mean_ablations:
                    predictions[f"mean_{arm}"] = draws.mean(axis=0, dtype=np.float64)
        spot_rows = []
        for seed, sampler in references.items():
            target, draws = sample(sampler, reference_adapter)
            predictions[target_names[seed]] = endpoint_mean(draws)
            for row in compare(base, calibrated, target):
                for column in ("L_path_base", "L_path_calibrated", "G_dyn"):
                    row[f"{column}_per_gene"] = row[column] / dimensions
                spot_rows.append({"target_seed": seed, "spot_index": int(spot), "spot": source.spot_names[spot], **row})
        return spot_rows, predictions

    detail, by_seed = collect_spots(
        args, source, spots, times, inputs, evaluate_spot, references, endpoints, resume,
    )
    missing = source.missing_mask.to(device)
    raw_truth = source.target_expression[spots.tolist()][:, missing].cpu().numpy()
    truth = unit_expression(raw_truth)
    genes = np.asarray(source.genes)[source.missing_mask.numpy()].tolist()
    base_scores = _endpoint_scores(truth, endpoints["baseline"], genes)
    calibrated_scores = _endpoint_scores(truth, endpoints["calibrated"], genes)
    gene_scores, completion = _paired_completion(base_scores, calibrated_scores)
    target_scores = pd.concat([
        _endpoint_scores(truth, endpoints[name], genes).assign(target_seed=seed).reset_index()
        for seed, name in target_names.items()
    ], ignore_index=True)
    diagnostics = None
    if translation_diagnostics:
        first_endpoints = {arm: endpoints[f"first_{arm}"] for arm in TRANSLATION_ARMS}
        mean_endpoints = {
            "baseline": endpoints["baseline"], "full_translation": endpoints["calibrated"],
            **{arm: endpoints[f"mean_{arm}"] for arm in mean_ablations},
        }
        diagnostics = {
            "selected_delta": delta,
            "first_evaluation_draw_index": args.fit_samples,
            "preclip_model_range_tolerance": PRECLIP_TOLERANCE,
            "by_k": [
                {"k": 1, "arms": _translation_completion(truth, genes, first_endpoints)},
                {"k": args.evaluation_samples, "arms": _translation_completion(
                    truth, genes, mean_endpoints, {"baseline": base_scores, "full_translation": calibrated_scores},
                )},
            ],
        }
        if reference_adapter is not None:
            # Synthetic shifts may leave [-1, 1]. Preserve the unbounded error as well.
            diagnostics["truth_outside_fraction"] = _outside_model_range_fraction(raw_truth)
            diagnostics["preclip_model_mse"] = {
                name: float(np.mean((np.stack(endpoints[name]) - raw_truth) ** 2))
                for name in ("baseline", "calibrated")
            }
    return spots, times, detail, by_seed, gene_scores, completion, target_scores, diagnostics


def collect_spots(args, source, spots, times, inputs, evaluate_spot, groups, endpoints, resume, *,
                  group_key="target_seed"):
    """Replay or evaluate matched spots, then integrate with equal weight per spot."""
    if resume is not None:
        resume.prepare(spots, times, groups, endpoints, int(source.missing_mask.sum()), args.num_times)
        if resume.completed:
            print(f"Fold {args.fold}: resuming with {resume.completed} of {len(spots)} committed spots.")
    rows = []
    progress = tqdm(inputs, total=len(spots), desc=f"Fold {args.fold}", unit="spot", disable=args.no_progress)
    for position, (spot, condition, noise) in enumerate(progress):
        # Advancing inputs also replays the original Flow noise stream for cached spots.
        saved = None if resume is None else resume.read(position, int(spot), source.spot_names[spot])
        if saved is None:
            spot_rows, predictions = evaluate_spot(spot, condition, noise)
            if resume is not None:
                resume.save(position, spot, spot_rows, predictions)
        else:
            spot_rows, predictions = saved
        rows.extend(spot_rows)
        for name, values in endpoints.items():
            values.append(predictions[name])
    detail = pd.DataFrame(rows)
    if not np.isfinite(detail[list(RISK_COLUMNS)]).all().all():
        raise FloatingPointError("Nonfinite path risks or weak residuals.")
    weighted = detail[list(RISK_COLUMNS)].multiply(detail["time_weight"], axis=0)
    return detail, weighted.groupby(detail[group_key]).sum().divide(len(spots))


@contextmanager
def _fold_report_directory(destination):
    with TemporaryDirectory(dir=destination.parent, prefix=".experiment-b-report-") as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        yield staged
        destination.rmdir()
        staged.rename(destination)


def load_evaluation(args):
    source_dir, _ = _paired_run_dirs(args)
    experiment = load_json(source_dir / "experiment.json")
    info = load_json(source_dir / "data_info.json")
    method = experiment.get("method")
    if method not in ("source_flow", "stdiff"):
        raise ValueError("Experiment B supports gene-attention Flow and stDiff.")
    device = resolve_device("cpu" if args.check_only else args.device)
    source, references, target_runs, partitions = _load_references(args, method, experiment, info, device)
    if method == "stdiff" and args.num_times > source.checkpoint["training_settings"]["diffusion_steps"]:
        raise ValueError("The stDiff snapshot interval count cannot exceed its reverse-step count.")
    return source, references, target_runs, partitions


def evaluate(args, *, loaded=None, reference_adapter=None, sample_cache=None):
    source, references, target_runs, partitions = loaded if loaded is not None else load_evaluation(args)
    source_dir, _ = _paired_run_dirs(args)
    experiment = load_json(source_dir / "experiment.json")
    info = load_json(source_dir / "data_info.json")
    method = experiment["method"]
    device = source.target_expression.device
    calibration, calibration_report = (None, None)
    translation_diagnostics = getattr(args, "translation_diagnostics", False)
    if args.calibration_dir:
        calibration, calibration_report = _selected_calibration(args, source, partitions)
        if translation_diagnostics:
            source_observed, bandwidth = _load_translation_test_observations(calibration_report["file"])
    if args.check_only:
        print(f"Fold {args.fold}: {method}, target seeds {sorted(references)}, {len(partitions[-1])} held-out ST spots.")
        return
    destination = Path(args.output_dir).expanduser().resolve()
    cache_dir_arg = getattr(args, "resume_spots", None)
    cache_dir = Path(cache_dir_arg).expanduser().resolve() if cache_dir_arg is not None else None
    if cache_dir is not None and (cache_dir.is_relative_to(destination) or destination.is_relative_to(cache_dir)):
        raise ValueError("--resume-spots and --output-dir must be separate directories.")
    settings = {key: getattr(args, key) for key in (
        "max_spots", "num_times", "fit_samples", "evaluation_samples", "batch_size", "rff_features", "ridge", "seed", "allow_failed_performance",
    )}
    if getattr(args, "translation_alpha", 1.0) != 1:
        settings["translation_alpha"] = args.translation_alpha
    if reference_adapter is not None:
        settings["controlled_shift"] = reference_adapter.description
    settings["diffusion_steps" if method == "stdiff" else "ode_steps"] = (
        source.checkpoint["training_settings"]["diffusion_steps"] if method == "stdiff" else args.ode_steps
    )
    report_header = {
        "protocol_version": 1, "method": method, "dataset": experiment["dataset"], "fold": args.fold,
        "split_seed": experiment["settings"]["split_seed"], "source_run_dir": str(source_dir),
        "source_checkpoint_sha256": sha256_file(source_dir / "checkpoints" / f"fold_{args.fold:02d}.pt"),
        "data_hashes": {key: info[key] for key in ("sc_sha256", "spatial_sha256")},
    }
    target_split = dict(zip(("train", "validation", "test"), partitions))
    identity = {
        **report_header, "settings": settings, "target_split": target_split,
        "target_runs": target_runs, "calibration": calibration_report,
        "target_spot_protocol": TARGET_HELD_OUT_SPOTS,
        "source_observed_test_sha256": (
            sha256_file(Path(calibration_report["file"]).with_name("source_observed_test.npy"))
            if translation_diagnostics else None
        ),
    }
    report_files = {"path_by_spot_time.csv", "path_by_seed.csv", "gene_metrics.csv", "target_gene_metrics.csv"}
    if translation_diagnostics:
        report_files.add("translation_diagnostics.json")
    if (destination / "summary.json").exists():
        existing = load_json(destination / "summary.json")
        hashes = existing.get("report_hashes", {})
        if set(hashes) != report_files or any(existing.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Fold inputs or settings changed. Choose a new output directory: {destination}")
        for filename, digest in hashes.items():
            if not (destination / filename).is_file() or sha256_file(destination / filename) != digest:
                raise ValueError(f"Report checksum mismatch: {filename}")
        print(f"Skipping verified fold {args.fold}: {destination}")
        return
    ensure_output_dir(destination)
    resume = None
    if cache_dir is not None:
        roots = (source_dir, *(Path(item["run_dir"]) for item in target_runs))
        resume = _SpotResume(cache_dir, {
            **identity, "output_dir": str(destination),
            "translation_diagnostics": translation_diagnostics,
            "run_metadata_hashes": {
                str(root): {name: sha256_file(root / name) for name in ("experiment.json", "data_info.json", "gene_folds.json")}
                for root in roots
            },
            **_resume_runtime(method, device),
        })

    with (resume.lock() if resume is not None else nullcontext()):
        spots, times, detail, by_seed, gene_scores, completion, target_scores, diagnostics = _evaluate_paths(
            args, source, references, partitions, method, calibration, device,
            translation_diagnostics=translation_diagnostics, resume=resume, reference_adapter=reference_adapter,
            sample_cache=sample_cache,
        )
        summary = {
            **identity, "genes": info["genes"], "missing_genes": gene_scores.index.tolist(),
            "evaluated_spot_indices": spots.tolist(),
            "path_estimator": "ode_galerkin_midpoint" if method == "source_flow" else "snapshot_interval_galerkin",
            "model_config": source.checkpoint["model_config"],
            "flow_mode": source_flow_mode(source.checkpoint["model_config"]) if method == "source_flow" else None,
            "time_grid": times, "endpoint_scale": "unit_expression_of_evaluation_draw_mean",
            "path_by_seed": by_seed.reset_index().to_dict("records"),
            "path_across_target_seeds": _path_summary(by_seed),
            "paired_completion": completion,
        }
        if diagnostics is not None:
            applied = diagnostics["selected_delta"]
            diagnostics = {
                "method": method, "dataset": experiment["dataset"], "fold": args.fold,
                "endpoint_scale": summary["endpoint_scale"],
                **diagnostics,
                **_translation_observed_diagnostics(source, spots, source_observed, bandwidth, applied),
            }
            if "translation_alpha" in settings:
                diagnostics.update(selected_delta=calibration_report["selected_delta"],
                                   translation_alpha=args.translation_alpha, applied_delta=applied)
        with _fold_report_directory(destination) as report_dir:
            detail.to_csv(report_dir / "path_by_spot_time.csv", index=False)
            by_seed.to_csv(report_dir / "path_by_seed.csv")
            gene_scores.to_csv(report_dir / "gene_metrics.csv")
            target_scores.to_csv(report_dir / "target_gene_metrics.csv", index=False)
            if diagnostics is not None:
                save_json(diagnostics, report_dir / "translation_diagnostics.json")
            summary["report_hashes"] = {name: sha256_file(report_dir / name) for name in sorted(report_files)}
            save_json(summary, report_dir / "summary.json")
        if resume is not None:
            resume.clear_endpoints()
    print(destination / "summary.json")


def summarize(fold_dirs, output_dir):
    reports = sorted((load_json(Path(root) / "summary.json") for root in fold_dirs), key=lambda r: r["fold"])
    if [report["fold"] for report in reports] != list(range(1, 6)):
        raise ValueError("Experiment B summary requires exactly five distinct folds (1–5).")
    first = reports[0]
    common = (
        "protocol_version", "method", "dataset", "split_seed", "source_run_dir", "data_hashes", "genes", "settings",
        "target_spot_protocol", "target_split", "evaluated_spot_indices", "path_estimator", "model_config", "flow_mode", "time_grid", "endpoint_scale",
    )
    target_runs = [(item["model_seed"], item["run_dir"]) for item in first["target_runs"]]
    calibration_keys = ("method", "seed", "max_fit_rows")
    for report in reports:
        if (
            any(report[key] != first[key] for key in common)
            or [(item["model_seed"], item["run_dir"]) for item in report["target_runs"]] != target_runs
            or any(report["calibration"][key] != first["calibration"][key] for key in calibration_keys)
            or sorted(item["target_seed"] for item in report["path_by_seed"]) != sorted(seed for seed, _ in target_runs)
        ):
            raise ValueError("Five-fold results differ in data, target seeds, spots, calibration or evaluation settings.")
    missing = [gene for report in reports for gene in report["missing_genes"]]
    if sorted(missing) != sorted(first["genes"]):
        raise ValueError("The five missing-gene folds must partition the complete gene list.")
    path_rows = pd.concat([pd.DataFrame(report["path_by_seed"]) for report in reports], ignore_index=True)
    if not np.isfinite(path_rows[list(RISK_COLUMNS)]).all().all():
        raise ValueError("Five-fold path risks must be finite.")
    by_seed = path_rows.groupby("target_seed")[list(RISK_COLUMNS)].mean()
    completion = {}
    for metric in METRICS:
        folds = [report["paired_completion"][metric] for report in reports]
        defined = [row for row in folds if row["paired_genes"] > 0]
        completion[metric] = {
            key: float(np.mean([row[key] for row in defined])) if len(defined) == 5 else None
            for key in ("base_mean", "calibrated_mean", "delta")
        }
        completion[metric].update(defined_folds=len(defined), paired_genes_by_fold=[row["paired_genes"] for row in folds])
    summary = {
        **{key: first[key] for key in common}, "target_runs": [dict(model_seed=seed, run_dir=root) for seed, root in target_runs],
        "calibration": {key: first["calibration"][key] for key in calibration_keys},
        "folds": [{"fold": report["fold"], "paired_completion": report["paired_completion"], "path_by_seed": report["path_by_seed"]} for report in reports],
        "path_by_seed": by_seed.reset_index().to_dict("records"),
        "path_across_target_seeds": _path_summary(by_seed), "paired_completion": completion,
    }
    destination = Path(output_dir)
    if (destination / "summary.json").is_file() and load_json(destination / "summary.json") == summary:
        if (destination / "path_by_seed.csv").is_file():
            return
    destination = ensure_output_dir(output_dir)
    by_seed.to_csv(destination / "path_by_seed.csv")
    save_json(summary, destination / "summary.json")
    print(destination / "summary.json")


def add_sampling_arguments(run, *, require_targets=True):
    run.add_argument("--source-run-dir", required=True)
    if require_targets:
        run.add_argument("--target-run-dir", action="append", required=True, help="Repeat for distinct target training seeds.")
    run.add_argument("--device")
    run.add_argument("--max-spots", type=int, default=0, help="0: all held-out ST spots.")
    run.add_argument("--num-times", type=int, default=8, help="ODE time points or stochastic-chain snapshot intervals.")
    run.add_argument("--fit-samples", type=int, default=16)
    run.add_argument("--evaluation-samples", type=int, default=16)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--rff-features", type=int, default=32)
    run.add_argument("--ode-steps", type=int, default=150)
    run.add_argument("--ridge", type=float, default=1e-4)
    run.add_argument("--seed", type=int, default=1202, help="Evaluation sampling seed.")
    run.add_argument("--allow-failed-performance", action="store_true", help="Diagnostics only: allow checkpoints below the validation gate.")
    run.add_argument("--no-progress", action="store_true")


def validate_sampling_arguments(run, args):
    if (
        min(args.fold, args.num_times, args.batch_size, args.ode_steps) < 1
        or min(args.fit_samples, args.evaluation_samples) < 2
        or min(args.max_spots, args.rff_features, args.seed) < 0
        or not np.isfinite(args.ridge) or args.ridge <= 0
    ):
        run.error("Invalid fold, sampling grid, draw counts, seed, batch size or ridge.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate", help="Preflight or evaluate one missing-gene fold.")
    add_sampling_arguments(run)
    run.add_argument("--calibration-dir", help="Prepared held-out calibration for this gene fold.")
    run.add_argument("--calibration-method", choices=CALIBRATION_METHODS, default="translation")
    run.add_argument("--translation-alpha", "--alpha", type=float, default=1.0)
    run.add_argument("--translation-diagnostics", action="store_true",
                     help="Score four paired Translation endpoint arms at K=1 and full K using the same draws.")
    run.add_argument("--resume-spots", metavar="DIR", help="Save and resume committed spots in a separate directory.")
    run.add_argument("--output-dir")
    run.add_argument("--sc-path")
    run.add_argument("--spatial-path")
    run.add_argument("--check-only", action="store_true")
    run.add_argument("--fold", type=int, default=1)
    aggregate = commands.add_parser("summarize", help="Aggregate all five folds with equal weights.")
    aggregate.add_argument("--fold-dir", action="append", required=True)
    aggregate.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "summarize":
        summarize(args.fold_dir, args.output_dir)
        return
    if not args.check_only and not (args.calibration_dir and args.output_dir):
        run.error("Evaluation requires --calibration-dir and --output-dir.")
    if args.translation_diagnostics and args.calibration_method != "translation":
        run.error("--translation-diagnostics requires --calibration-method translation.")
    if args.translation_alpha != 1 and (not args.calibration_dir or args.calibration_method != "translation"):
        run.error("--translation-alpha requires a prepared Translation calibration.")
    validate_sampling_arguments(run, args)
    evaluate(args)


if __name__ == "__main__":
    main()
