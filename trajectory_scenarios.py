"""Paired static, accumulating and returning shifts of one frozen generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import experiment_b as paired
from calibration_method import SharedTranslation
from metric import unit_expression
from source_flow import MISSING_ONLY_FLOW, load_source_flow_run, source_flow_mode
from source_flow_training import split_target_spots
from utils import ensure_output_dir, load_json, resolve_device, save_json, sha256_file


CASES = {"A": "static", "B": "accumulating", "C": "returning"}


def displacement(case, times, delta):
    """Missing-coordinate displacement and its derivative in generation time."""
    t = np.asarray(times, dtype=np.float64)
    if case == "A":
        return np.full_like(t, delta), np.zeros_like(t)
    if case == "B":
        return delta * t, np.full_like(t, delta)
    if case == "C":
        angle = 2 * np.pi * t
        offset = np.where((t == 0) | (t == 1), 0., delta * np.sin(angle))
        return offset, 2 * np.pi * delta * np.cos(angle)
    raise ValueError(f"Unknown scenario {case}")


def reference_path(case, source_path, times, delta):
    """Transport the unshifted draws independently of the plug-in output."""
    offset, rate = displacement(case, times, delta)
    if isinstance(source_path, tuple):  # Flow samples the ODE at interval midpoints.
        states, velocity = source_path
        return states + offset[:, None, None], velocity + rate[:, None, None]
    # stDiff velocities are reconstructed from the translated marginal snapshots.
    return source_path + offset.astype(source_path.dtype)[:, None, None]


def load_source(args, method, device):
    if method == "stdiff":
        from stdiff_protocol import require_stdiff_performance

        source, _ = paired.load_stdiff_source(args, device)
        if not args.allow_failed_performance:
            require_stdiff_performance(source.checkpoint, args.evaluation_samples)
        return source
    if method != "source_flow":
        raise ValueError("Expected a source stDiff or missing-only Flow run.")
    source = load_source_flow_run(
        args.source_run_dir, fold=args.fold, device=device, sc_path=args.sc_path,
        spatial_path=args.spatial_path, ode_steps=args.ode_steps, require_row_separable=True,
        require_observed_only_preprocessing=True, require_validated_performance=not args.allow_failed_performance,
    )
    if source_flow_mode(source.checkpoint["model_config"]) != MISSING_ONLY_FLOW:
        raise ValueError("Use missing-only Flow for trajectory scenarios.")
    if not args.allow_failed_performance:
        gate = source.checkpoint["source_performance"]
        if gate["num_noise_samples"] != args.evaluation_samples or gate["ode_steps"] != args.ode_steps:
            raise ValueError("Flow validation and evaluation sampling budgets differ.")
    return source


def evaluate_paths(args, source, test_indices, method, resume=None):
    device = source.target_expression.device
    spots, times, inputs, draw, compare = paired.path_sampling_plan(args, source, test_indices, method, device)
    observed = source.observed_mask.to(device)
    dimensions = int(source.missing_mask.sum())
    adapter = SharedTranslation(args.delta)
    shifted = any(case in ("A", "B") for case in args.cases)
    endpoints = {"original": []}
    if shifted:
        endpoints.update(baseline=[], calibrated=[])

    def evaluate_spot(spot, condition, noise):
        # Every call replays the same Flow noise or stDiff reverse-chain seed.
        original, draws = draw(spot, condition, noise, source.sampler)
        samples = {"original": draws}
        if shifted:
            target_condition = condition.clone()
            target_condition[observed] = adapter.forward_condition(condition[observed])
            base, samples["baseline"] = draw(spot, target_condition, noise, source.sampler)
            cal, samples["calibrated"] = draw(spot, target_condition, noise, source.sampler, adapter)
        rows = []
        for case in args.cases:
            target = reference_path(case, original, times, args.delta)
            # C has zero observable and endpoint shift. Static calibration is the identity.
            before, after = (original, original) if case == "C" else (base, cal)
            for row in compare(before, after, target):
                for key in ("L_path_base", "L_path_calibrated", "G_dyn"):
                    row[key + "_per_gene"] = row[key] / dimensions
                rows.append(dict(case=case, spot_index=int(spot), spot=source.spot_names[spot], **row))
        means = {k: v[args.fit_samples:].mean(axis=0, dtype=np.float64) for k, v in samples.items()}
        return rows, means

    detail, risks = paired.collect_spots(
        args, source, spots, times, inputs, evaluate_spot, args.cases, endpoints, resume, group_key="case",
    )
    truth = source.target_expression[spots.tolist()][:, ~observed].cpu().numpy().astype(np.float64)
    genes = np.asarray(source.genes)[source.missing_mask.numpy()].tolist()
    arrays = {k: np.stack(v) for k, v in endpoints.items()}
    summaries, scores = [], []
    for case in args.cases:
        offsets, _ = displacement(case, [0., 1.], args.delta)
        endpoint = offsets[-1]
        reference = arrays["original"] + endpoint
        actual = truth + endpoint
        if case == "C":
            before = after = arrays["original"]
        else:
            before, after = arrays["baseline"], arrays["calibrated"]
        table, completion = paired._paired_completion(
            paired._endpoint_scores(unit_expression(actual), before, genes),
            paired._endpoint_scores(unit_expression(actual), after, genes),
        )
        scores.append(table.assign(case=case).reset_index())
        row = dict(case=case, fold=args.fold, initial_shift=offsets[0], endpoint_shift=endpoint,
                   held_out_spots=len(spots), **risks.loc[case].to_dict())
        # Analytic paired-trajectory control, distinct from the fitted field loss.
        row["imposed_velocity_energy_per_gene"] = {"A": 0., "B": 0.5, "C": np.pi**2}[case] * args.delta**2
        for arm, prediction in (("base", before), ("calibrated", after)):
            row[f"reference_mse_{arm}"] = float(np.mean((prediction - reference) ** 2))
            row[f"preclip_mse_{arm}"] = float(np.mean((prediction - actual) ** 2))
        for metric, values in completion.items():
            for key, value in values.items():
                row[f"{metric}_{key}"] = value
        summaries.append(row)
    return spots, times, genes, detail, pd.concat(scores, ignore_index=True), summaries


def evaluate_fold(args, experiment, protocol, root):
    fold_dir = root / f"fold{args.fold}"
    checkpoint = Path(args.source_run_dir) / "checkpoints" / f"fold_{args.fold:02d}.pt"
    identity = dict(protocol=protocol, fold=args.fold, checkpoint_sha256=sha256_file(checkpoint))
    summary = fold_dir / "summary.json"
    if summary.exists():
        saved = load_json(summary)
        hashes = saved["hashes"]
        if (saved["identity"] != identity
                or set(hashes) != {"path_by_spot_time.csv", "gene_metrics.csv"}
                or any(sha256_file(fold_dir / name) != digest for name, digest in hashes.items())):
            raise ValueError(f"Checkpoint or results changed in {fold_dir}.")
        print(f"Skipping verified fold {args.fold}")
        return saved

    source = load_source(args, experiment["method"], resolve_device(args.device))
    _, _, test = split_target_spots(len(source.spot_names), seed=experiment["settings"]["split_seed"])
    resume = paired._SpotResume(root / ".resume" / fold_dir.name, identity, group_key="case")
    with resume.lock():
        ensure_output_dir(fold_dir)
        spots, times, genes, detail, scores, rows = evaluate_paths(
            args, source, sorted(test.tolist()), experiment["method"], resume,
        )
        temporal = detail.groupby(["case", "time"])[["time_weight", *paired.RISK_COLUMNS]].mean().reset_index()
        temporal["G_dyn_contribution"] = temporal["time_weight"] * temporal["G_dyn"]
        temporal["fold"] = args.fold
        with paired._fold_report_directory(fold_dir) as stage:
            detail.to_csv(stage / "path_by_spot_time.csv", index=False)
            scores.to_csv(stage / "gene_metrics.csv", index=False)
            saved = dict(identity=identity, spots=spots.tolist(), time_grid=times, missing_genes=genes,
                         rows=rows, temporal=temporal.to_dict("records"),
                         hashes={p.name: sha256_file(p) for p in stage.glob("*.csv")})
            save_json(saved, stage / "summary.json")
        resume.clear_endpoints()
    return saved


def run(args):
    source_dir = Path(args.source_run_dir).expanduser().resolve()
    experiment = load_json(source_dir / "experiment.json")
    if experiment.get("training_domain", "source") != "source":
        raise ValueError("A frozen source run is required.")
    method = experiment["method"]
    settings = {key: value for key, value in vars(args).items()
                if key not in ("folds", "fold", "output_dir", "no_progress", "device", "source_run_dir")}
    protocol = dict(
        dataset=experiment["dataset"], method=method, source_run_dir=str(source_dir),
        reference="same_frozen_source", calibration="known_static_translation", settings=settings,
        metadata={n: sha256_file(source_dir / n) for n in ("experiment.json", "data_info.json", "gene_folds.json")},
        script_sha256=sha256_file(__file__), **paired._resume_runtime(method, resolve_device(args.device)),
    )
    root = Path(args.output_dir).expanduser().resolve()
    manifest = root / "protocol.json"
    if manifest.exists():
        if load_json(manifest) != protocol:
            raise ValueError("Scenario settings or inputs changed. Choose a new output directory.")
    else:
        ensure_output_dir(root)
        save_json(protocol, manifest)
    reports = []
    # Include previously completed folds even when resuming with a different subset.
    for fold in range(1, 6):
        if fold not in args.folds and not (root / f"fold{fold}" / "summary.json").exists():
            continue
        args.fold = fold
        reports.append(evaluate_fold(args, experiment, protocol, root))
    if any(r["spots"] != reports[0]["spots"] or r["time_grid"] != reports[0]["time_grid"] for r in reports):
        raise ValueError("Folds must share the test spots and time grid.")
    table = pd.DataFrame([row for r in reports for row in r["rows"]])
    temporal = pd.DataFrame([row for r in reports for row in r["temporal"]])
    table.to_csv(root / "by_fold.csv", index=False)
    temporal.to_csv(root / "by_fold_time.csv", index=False)
    if len(reports) == 5:
        covered = sorted(g for r in reports for g in r["missing_genes"])
        if covered != sorted(load_json(source_dir / "data_info.json")["genes"]):
            raise ValueError("Five folds must partition the genes.")
        # Never pool genes across folds or silently drop an undefined fold.
        numeric = table.set_index("case").drop(columns="fold").astype(float)
        means = numeric.groupby(level=0).agg(lambda x: x.mean(skipna=False))
        means.to_csv(root / "five_fold.csv")
        temporal.drop(columns="fold").groupby(["case", "time"]).mean().to_csv(root / "five_fold_time.csv")
    print(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    paired.add_sampling_arguments(parser, require_targets=False)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sc-path")
    parser.add_argument("--spatial-path")
    parser.add_argument("--folds", "--fold", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--delta", type=float, default=0.2, help="Known shift in model coordinates.")
    args = parser.parse_args(argv)
    args.fold = args.folds[0]
    paired.validate_sampling_arguments(parser, args)
    if len(set(args.folds)) != len(args.folds) or len(set(args.cases)) != len(args.cases):
        parser.error("Folds and cases must be unique.")
    if not np.isfinite(args.delta) or args.delta == 0:
        parser.error("Use a finite nonzero shift.")
    if "C" in args.cases and args.num_times < 4:
        parser.error("Use at least four time intervals to resolve the returning shift.")
    run(args)


if __name__ == "__main__":
    main()
