"""Experiment B: paired held-out path risks and completion scores for Flow or stDiff."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from calibration_method import CALIBRATION_METHODS, calibration_filename
from flow_path_comparison import (
    _calibration_metadata, _compare_time, _evaluation_plan, _load_pairs,
    _paired_run_dirs, _path_samples, _spot_inputs,
)
from metric import score_completion, unit_expression
from random_re_masking import build_masked_condition
from snapshot_path import compare_snapshots
from source_flow import TARGET_HELD_OUT_SPOTS, source_flow_architecture, source_flow_mode, target_spot_partitions
from utils import ensure_output_dir, load_json, resolve_device, save_json, sha256_file


METRICS = ("MSE", "SPCC", "SSIM", "RMSE", "JS")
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


def _load_stdiff_pairs(args, device):
    from Dataloader import load_paired_h5ad, preprocess_pair
    from model import build_model
    from stdiff_protocol import load_stdiff_checkpoint, read_stdiff_metadata, validate_stdiff_reference

    source_dir, target_dirs = _paired_run_dirs(args)
    metadata = read_stdiff_metadata(source_dir, "source")
    checkpoint, source_config = load_stdiff_checkpoint(metadata, args.fold)

    def model_from(checkpoint, config):
        model = build_model("stdiff", **config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return model.to(device).eval().requires_grad_(False)

    source_model = model_from(checkpoint, source_config)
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
    del checkpoint, prepared, sc, st
    for root in target_dirs:
        target_metadata = read_stdiff_metadata(root, "target")
        target, config = load_stdiff_checkpoint(target_metadata, args.fold)
        validate_stdiff_reference(metadata, target_metadata, source_config, config)
        target_model = model_from(target, config)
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
    adapter, parameters = definition.read_selected(metadata)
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
    loader = get_data_loader(values, values, batch_size=args.batch_size, is_shuffle=False)
    seed = int(np.random.SeedSequence([args.seed, int(spot)]).generate_state(1, dtype=np.uint64)[0])
    wanted = set(steps)
    snapshots = []

    def capture(completed_steps, states):
        if completed_steps in wanted:
            values = states[:, missing].cpu().numpy()
            snapshots.append(calibration.forward_condition(values) if calibration is not None else values)

    sample_stdiff(
        model, loader, scheduler, mask=source.observed_mask.numpy(), ground_truth=values,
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


def _path_summary(by_seed: pd.DataFrame) -> dict:
    return {
        column: {"mean": float(by_seed[column].mean()),
                 "sample_std": float(by_seed[column].std(ddof=1)) if len(by_seed) > 1 else None}
        for column in RISK_COLUMNS
    }


def _evaluate_paths(args, source, references, partitions, method, adapter, device):
    dimensions = int(source.missing_mask.sum())
    spots, waves, probes, times = _evaluation_plan(args, np.asarray(partitions[-1]), dimensions)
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
    else:
        inputs = _spot_inputs(args, source, spots)
    missing = source.missing_mask.to(device)
    rows = []
    endpoint_base, endpoint_calibrated = [], []
    endpoint_targets = {seed: [] for seed in references}
    for spot, condition, noise in tqdm(inputs, total=len(spots), desc=f"Fold {args.fold}", unit="spot", disable=args.no_progress):
        if method == "stdiff":
            def sample(model, calibration=None):
                path = _stdiff_snapshots(args, model, scheduler, condition, source, spot, steps, device, calibration)
                return path, path[-1]

            compare = _snapshot_time_scores
        else:
            def sample(model, calibration=None):
                states, velocity, endpoint = _path_samples(
                    model, condition, missing, noise, times, args.batch_size,
                    calibration=calibration, include_endpoint=True,
                )
                return (states, velocity), endpoint

            compare = _flow_time_scores

        def endpoint_mean(draws):
            return draws[args.fit_samples:].mean(axis=0, dtype=np.float64)

        base, draws = sample(source.sampler)
        endpoint_base.append(endpoint_mean(draws))
        if adapter is None:
            calibrated = base
        else:
            calibrated, draws = sample(source.sampler, adapter)
        endpoint_calibrated.append(endpoint_mean(draws))
        for seed, sampler in references.items():
            target, draws = sample(sampler)
            endpoint_targets[seed].append(endpoint_mean(draws))
            for row in compare(args, base, calibrated, target, times, waves, probes):
                for column in ("L_path_base", "L_path_calibrated", "G_dyn"):
                    row[f"{column}_per_gene"] = row[column] / dimensions
                rows.append({"target_seed": seed, "spot_index": int(spot), "spot": source.spot_names[spot], **row})
    detail = pd.DataFrame(rows)
    if not np.isfinite(detail[list(RISK_COLUMNS)]).all().all():
        raise FloatingPointError("Nonfinite path risks or weak residuals.")
    # Time weights integrate one conditional path. Every selected spot has equal weight.
    weighted = detail[list(RISK_COLUMNS)].multiply(detail["time_weight"], axis=0)
    by_seed = weighted.groupby(detail["target_seed"]).sum().divide(len(spots))
    truth = unit_expression(source.target_expression[spots.tolist()][:, missing].cpu().numpy())
    genes = np.asarray(source.genes)[source.missing_mask.numpy()].tolist()
    base_scores = _endpoint_scores(truth, endpoint_base, genes)
    calibrated_scores = _endpoint_scores(truth, endpoint_calibrated, genes)
    gene_scores, completion = _paired_completion(base_scores, calibrated_scores)
    target_scores = pd.concat([
        _endpoint_scores(truth, values, genes).assign(target_seed=seed).reset_index()
        for seed, values in endpoint_targets.items()
    ], ignore_index=True)
    return spots, times, detail, by_seed, gene_scores, completion, target_scores


def evaluate(args):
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
    calibration, calibration_report = (None, None)
    if args.calibration_dir:
        calibration, calibration_report = _selected_calibration(args, source, partitions)
    if args.check_only:
        print(f"Fold {args.fold}: {method}, target seeds {sorted(references)}, {len(partitions[-1])} held-out ST spots.")
        return
    destination = ensure_output_dir(args.output_dir)
    spots, times, detail, by_seed, gene_scores, completion, target_scores = _evaluate_paths(
        args, source, references, partitions, method, calibration, device,
    )
    detail.to_csv(destination / "path_by_spot_time.csv", index=False)
    by_seed.to_csv(destination / "path_by_seed.csv")
    gene_scores.to_csv(destination / "gene_metrics.csv")
    target_scores.to_csv(destination / "target_gene_metrics.csv", index=False)
    settings = {key: getattr(args, key) for key in (
        "max_spots", "num_times", "fit_samples", "evaluation_samples", "batch_size", "rff_features", "ridge", "seed", "allow_failed_performance",
    )}
    settings["diffusion_steps" if method == "stdiff" else "ode_steps"] = (
        source.checkpoint["training_settings"]["diffusion_steps"] if method == "stdiff" else args.ode_steps
    )
    summary = {
        "protocol_version": 1, "method": method, "dataset": experiment["dataset"], "fold": args.fold,
        "split_seed": experiment["settings"]["split_seed"], "source_run_dir": str(source_dir),
        "source_checkpoint_sha256": sha256_file(source_dir / "checkpoints" / f"fold_{args.fold:02d}.pt"),
        "data_hashes": {key: info[key] for key in ("sc_sha256", "spatial_sha256")},
        "genes": info["genes"], "missing_genes": gene_scores.index.tolist(), "settings": settings,
        "target_spot_protocol": TARGET_HELD_OUT_SPOTS,
        "target_split": dict(zip(("train", "validation", "test"), partitions)),
        "evaluated_spot_indices": spots.tolist(), "target_runs": target_runs, "calibration": calibration_report,
        "path_estimator": "ode_galerkin_midpoint" if method == "source_flow" else "snapshot_interval_galerkin",
        "model_config": source.checkpoint["model_config"],
        "flow_mode": source_flow_mode(source.checkpoint["model_config"]) if method == "source_flow" else None,
        "time_grid": times, "endpoint_scale": "unit_expression_of_evaluation_draw_mean",
        "path_by_seed": by_seed.reset_index().to_dict("records"),
        "path_across_target_seeds": _path_summary(by_seed),
        "paired_completion": completion,
    }
    save_json(summary, destination / "summary.json")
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
    destination = ensure_output_dir(output_dir)
    by_seed.to_csv(destination / "path_by_seed.csv")
    save_json({
        **{key: first[key] for key in common}, "target_runs": [dict(model_seed=seed, run_dir=root) for seed, root in target_runs],
        "calibration": {key: first["calibration"][key] for key in calibration_keys},
        "folds": [{"fold": report["fold"], "paired_completion": report["paired_completion"], "path_by_seed": report["path_by_seed"]} for report in reports],
        "path_by_seed": by_seed.reset_index().to_dict("records"),
        "path_across_target_seeds": _path_summary(by_seed), "paired_completion": completion,
    }, destination / "summary.json")
    print(destination / "summary.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate", help="Preflight or evaluate one missing-gene fold.")
    run.add_argument("--source-run-dir", required=True)
    run.add_argument("--target-run-dir", action="append", required=True, help="Repeat for distinct target training seeds.")
    run.add_argument("--calibration-dir", help="Prepared held-out calibration for this gene fold.")
    run.add_argument("--calibration-method", choices=CALIBRATION_METHODS, default="translation")
    run.add_argument("--output-dir")
    run.add_argument("--sc-path")
    run.add_argument("--spatial-path")
    run.add_argument("--device")
    run.add_argument("--check-only", action="store_true")
    run.add_argument("--fold", type=int, default=1)
    run.add_argument("--max-spots", type=int, default=0, help="0: all held-out ST spots.")
    run.add_argument("--num-times", type=int, default=5, help="ODE time points or stochastic-chain snapshot intervals.")
    run.add_argument("--fit-samples", type=int, default=128)
    run.add_argument("--evaluation-samples", type=int, default=128)
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--rff-features", type=int, default=32)
    run.add_argument("--ode-steps", type=int, default=20)
    run.add_argument("--ridge", type=float, default=1e-4)
    run.add_argument("--seed", type=int, default=1202, help="Evaluation sampling seed.")
    run.add_argument("--allow-failed-performance", action="store_true", help="Diagnostic Flow only: bypass its validation quality gate.")
    run.add_argument("--no-progress", action="store_true")
    aggregate = commands.add_parser("summarize", help="Aggregate all five folds with equal weights.")
    aggregate.add_argument("--fold-dir", action="append", required=True)
    aggregate.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "summarize":
        summarize(args.fold_dir, args.output_dir)
        return
    if not args.check_only and not (args.calibration_dir and args.output_dir):
        run.error("Evaluation requires --calibration-dir and --output-dir.")
    if (
        min(args.fold, args.num_times, args.batch_size, args.ode_steps) < 1
        or min(args.fit_samples, args.evaluation_samples) < 2
        or min(args.max_spots, args.rff_features, args.seed) < 0
        or not np.isfinite(args.ridge) or args.ridge <= 0
    ):
        run.error("Invalid fold, sampling grid, draw counts, seed, batch size or ridge.")
    evaluate(args)


if __name__ == "__main__":
    main()
