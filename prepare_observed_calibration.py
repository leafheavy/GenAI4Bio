"""Fit and freeze shared calibration candidates for completion evaluation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist

try:
    from .calibration_method import (
        CALIBRATION_CHOICES, DEFAULT_CALIBRATION_METHOD, SPATIAL_MEAN_BASES, SPATIAL_MEAN_NEIGHBORS,
        calibration_filename, calibration_outputs, freeze_observed_calibration, prepared_calibration_method,
    )
    from .calibration_method import SharedTranslation as SharedTranslation
    from .utils import DEFAULT_SPADIT_EVALUATION_DIR, load_json, resolve_device, save_json, sha256_file
except ImportError:
    from calibration_method import (
        CALIBRATION_CHOICES, DEFAULT_CALIBRATION_METHOD, SPATIAL_MEAN_BASES, SPATIAL_MEAN_NEIGHBORS,
        calibration_filename, calibration_outputs, freeze_observed_calibration, prepared_calibration_method,
    )
    from calibration_method import SharedTranslation as SharedTranslation
    from utils import DEFAULT_SPADIT_EVALUATION_DIR, load_json, resolve_device, save_json, sha256_file


def _save_spatial_calibration(output: Path, name: str, base: dict) -> Path:
    with calibration_outputs(output, name, "calibration.json") as (json_path,):
        save_json({
            **base,
            "calibration_method": name,
            "base_calibration_method": SPATIAL_MEAN_BASES[name],
            "spatial_mean": {"requested_neighbors": SPATIAL_MEAN_NEIGHBORS},
        }, json_path)
    return output


def prepare(args: argparse.Namespace, *, condition_shift: float | None = None) -> Path:
    try:
        from .Dataloader import GENE_LOCAL_PREPROCESSING, read_h5ad, scale_gene_local
        from .source_flow import TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS, target_spot_partitions
    except ImportError:
        from Dataloader import GENE_LOCAL_PREPROCESSING, read_h5ad, scale_gene_local
        from source_flow import TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS, target_spot_partitions

    requested = getattr(args, "calibration_method", DEFAULT_CALIBRATION_METHOD)
    spatial_base = SPATIAL_MEAN_BASES.get(requested)
    method_name = spatial_base or requested
    if condition_shift is not None and (requested != "translation" or not args.target_run_dir):
        raise ValueError("Controlled shifts require held-out Translation calibration.")
    source_run = Path(args.source_run_dir).expanduser()
    target_run = Path(args.target_run_dir).expanduser() if args.target_run_dir else None
    source_info = load_json(source_run / "data_info.json")
    hashes = {key: source_info[key] for key in ("sc_sha256", "spatial_sha256")}
    if target_run is not None:
        target_info = load_json(target_run / "data_info.json")
        if target_info["spatial_sha256"] != hashes["spatial_sha256"]:
            raise ValueError("Source and target runs must share the ST dataset.")

    checkpoint_name = f"checkpoints/fold_{args.fold:02d}.pt"
    source = torch.load(source_run / checkpoint_name, map_location="cpu", weights_only=False)
    target = (
        torch.load(target_run / checkpoint_name, map_location="cpu", weights_only=False)
        if target_run is not None else None
    )
    genes = tuple(source["genes"])
    mask = np.asarray(source["mask"], dtype=bool)
    if tuple(source_info["genes"]) != genes or mask.shape != (len(genes),) or not mask.any() or mask.all():
        raise ValueError("The source checkpoint must contain the expected genes and a partial mask.")
    source_preprocessing = source.get("preprocessing")
    if source.get("method") in ("stdiff", "spadit"):
        experiment = load_json(source_run / "experiment.json")
        epochs = experiment["settings"]["epochs"]
        if source["method"] == "stdiff":
            from stdiff_protocol import completed_stdiff_epoch
            complete = completed_stdiff_epoch(source, epochs)
        else:
            complete = source.get("epoch") == epochs
        if experiment.get("method") != source["method"] or not complete:
            raise ValueError(f"Observed calibration requires a completed {source['method']} fold checkpoint.")
        source_preprocessing = experiment.get("preprocessing")
    if args.output_dir is not None:
        output = Path(args.output_dir).expanduser().resolve()
    elif source.get("method") == "spadit":
        run = f"{experiment['dataset']}_seed{experiment['settings']['split_seed']}"
        output = DEFAULT_SPADIT_EVALUATION_DIR / "calibration" / f"{run}_fold{args.fold}"
    else:
        raise ValueError("--output-dir is required for non-SpaDiT runs.")
    for domain, checkpoint in (("source", source), ("target", target)):
        if checkpoint is None:
            continue
        methods = ("source_flow", "stdiff", "spadit") if domain == "source" else ("source_flow", "stdiff")
        preprocessing = source_preprocessing if domain == "source" else checkpoint.get("preprocessing")
        if (
            checkpoint.get("method") not in methods
            or checkpoint.get("training_domain", "source") != domain
            or checkpoint.get("training_status", "complete") != "complete"
            or checkpoint.get("fold") != args.fold
            or preprocessing != GENE_LOCAL_PREPROCESSING
            or tuple(checkpoint["genes"]) != genes
            or not np.array_equal(checkpoint["mask"], mask)
        ):
            raise ValueError(f"Incompatible {domain} checkpoint for observed calibration.")
    stdiff_target = None
    if target is not None and target["method"] == "stdiff":
        from stdiff_protocol import read_stdiff_metadata, validate_stdiff_checkpoint, validate_stdiff_reference

        stdiff_source = read_stdiff_metadata(source_run, "source")
        stdiff_target = read_stdiff_metadata(target_run, "target")
        source_config = validate_stdiff_checkpoint(stdiff_source, source, args.fold)
        target_config = validate_stdiff_checkpoint(stdiff_target, target, args.fold)
        validate_stdiff_reference(stdiff_source, stdiff_target, source_config, target_config)
    del source, checkpoint

    sc_path = Path(args.sc_path or source_info["sc_h5ad"]).expanduser()
    spatial_path = Path(args.spatial_path or source_info["spatial_h5ad"]).expanduser()
    if sha256_file(sc_path) != hashes["sc_sha256"] or sha256_file(spatial_path) != hashes["spatial_sha256"]:
        raise ValueError("H5AD files differ from the source training inputs.")
    sc = read_h5ad(sc_path)
    st = read_h5ad(spatial_path)
    if tuple(sc.var_names) != genes or tuple(st.var_names) != genes:
        raise ValueError("H5AD gene order differs from the checkpoint.")
    if target is None:
        target_spot_protocol = TARGET_ALL_SPOTS
        target_train = target_test = np.arange(st.n_obs)
        target_validation = None
    else:
        target_spot_protocol = target.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS)
        if stdiff_target is not None:
            from source_flow_training import validate_heldout_target_split

            target_train, target_validation, target_test = validate_heldout_target_split(
                target, stdiff_target.experiment, st.n_obs,
                split_seed=stdiff_source.experiment["settings"]["split_seed"],
            )
        else:
            target_train, target_validation, target_test = target_spot_partitions(target, st.n_obs)
    del target
    all_target_spots = target_spot_protocol == TARGET_ALL_SPOTS

    rng = np.random.default_rng(args.seed)
    if sc.n_obs < 5:
        raise ValueError("At least five original source rows are required for calibration splits.")
    heldout_count = max(1, round(0.2 * sc.n_obs))
    source_test, source_validation, source_train = np.split(
        rng.permutation(sc.n_obs), [heldout_count, 2 * heldout_count]
    )

    # Legacy full-spot fits use the whole ST matrix in row order.
    target_train_indices = None
    if not all_target_spots or not np.array_equal(target_train, np.arange(st.n_obs)):
        target_train_indices = target_train.tolist()
    metadata = {
        "fold": args.fold,
        "preprocessing": GENE_LOCAL_PREPROCESSING,
        "observed_genes": [gene for gene, keep in zip(genes, mask) if keep],
        **hashes,
        "source_test_indices": np.sort(source_test).tolist(),
        "target_train_indices": target_train_indices,
        "target_validation_indices": None if all_target_spots else target_validation.tolist(),
        "target_test_indices": np.sort(target_test).tolist(),
        "target_spot_protocol": target_spot_protocol,
        "seed": args.seed,
        "max_fit_rows": args.max_fit_rows,
    }
    if condition_shift is not None:
        metadata["condition_shift"] = condition_shift
    if spatial_base:
        base_path = output / calibration_filename("calibration.json", spatial_base)
        try:
            base = load_json(base_path)
        except FileNotFoundError:
            base = None
        if base is not None and "condition_shift" not in base and all(base.get(key) == value for key, value in metadata.items()):
            try:
                _, method = prepared_calibration_method(base, spatial_base)
                method.read_selected(base)
            except ValueError:
                pass  # Refit when the saved base uses an older format.
            else:
                return _save_spatial_calibration(output, requested, base)

    sample_limit = args.max_fit_rows or 512

    def subset(rows: np.ndarray) -> np.ndarray:
        return np.sort(rng.choice(rows, size=min(sample_limit, len(rows)), replace=False))

    def observed(adata, rows: np.ndarray) -> np.ndarray:
        matrix = adata[rows, mask].copy()
        raw = matrix.X.data if hasattr(matrix.X, "toarray") else matrix.X
        if not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError("Raw observed expression must be finite and nonnegative.")
        scale_gene_local(matrix)
        values = matrix.X.toarray() if hasattr(matrix.X, "toarray") else matrix.X
        expression = np.asarray(values, dtype=np.float64) * 2 - 1
        if condition_shift is not None and adata is st:
            expression += condition_shift
        return expression

    source_fit = observed(sc, subset(source_train))
    target_fit = observed(st, target_train if all_target_spots else subset(target_train))
    source_val = observed(sc, subset(source_validation))
    target_val = target_fit if all_target_spots else observed(st, subset(target_validation))
    bandwidth_target = target_fit
    if all_target_spots and len(target_fit) > sample_limit:
        bandwidth_target = target_fit[subset(np.arange(len(target_fit)))]
    distances = pdist(np.concatenate((source_fit, bandwidth_target)))
    positive = distances[distances > 0]
    if not len(positive):
        raise ValueError("Training observations have no positive pairwise distance for RBF bandwidth.")
    bandwidth = float(np.median(positive))
    # Keep the bandwidth and validation draws comparable with earlier runs.
    # Only the training rows passed to the fit expand in the full-data protocol.
    if args.max_fit_rows == 0:
        if len(source_fit) < len(source_train):
            source_fit = observed(sc, np.sort(source_train))
        if len(target_fit) < len(target_train):
            target_fit = observed(st, np.sort(target_train))
    # Full-spot calibration uses the same ST observations for fitting and selection.
    device = resolve_device(getattr(args, "device", None) or "cpu")
    if device.type != "cpu":
        source_fit = torch.as_tensor(source_fit, device=device)
        source_val = torch.as_tensor(source_val, device=device)
        target_fit_tensor = torch.as_tensor(target_fit, device=device)
        target_val = target_fit_tensor if target_val is target_fit else torch.as_tensor(target_val, device=device)
        target_fit = target_fit_tensor
    calibration = freeze_observed_calibration(
        method_name, source_fit, target_fit, source_val, target_val, bandwidth,
    )

    metadata = {
        **calibration,
        **metadata,
        "source_fit_count": len(source_fit),
        "target_fit_count": len(target_fit),
        "source_validation_count": len(source_val),
        "target_validation_count": len(target_val),
        "mmd_bandwidth": bandwidth,
    }
    if spatial_base:
        return _save_spatial_calibration(output, requested, metadata)
    with calibration_outputs(output, method_name, "source_observed_test.npy", "calibration.json") as (array_path, json_path):
        np.save(array_path, observed(sc, np.sort(source_test)).astype(np.float32))
        save_json(metadata, json_path)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-dir", required=True, help="Source Flow, stDiff or SpaDiT training run.")
    parser.add_argument(
        "--target-run-dir",
        help="Use the ST reference's spot protocol. Omit to calibrate on all ST spots.",
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--sc-path")
    parser.add_argument("--spatial-path")
    parser.add_argument(
        "--output-dir", help=f"Required except for SpaDiT, which defaults to {DEFAULT_SPADIT_EVALUATION_DIR}/calibration/<run>_fold<n>.",
    )
    parser.add_argument(
        "--device", default=os.getenv("DEVICE") or "cpu", help="Fitting device (default: $DEVICE or cpu).",
    )
    parser.add_argument(
        "--calibration_method", "--calibration-method",
        choices=CALIBRATION_CHOICES, default=DEFAULT_CALIBRATION_METHOD,
        help="Prepare a pointwise map or a spatial-mean JSON with its frozen base map.",
    )
    parser.add_argument(
        "--max-fit-rows", type=int, default=0,
        help="Use all training rows by default (0), with up to 512 rows per domain for bandwidth "
             "and held-out validation. A limit of 2 or more restores capped sampling. "
             "The all-spots ST protocol always uses every ST spot for fitting and validation.",
    )
    parser.add_argument("--seed", type=int, default=1212)
    args = parser.parse_args(argv)
    if args.fold < 1 or args.max_fit_rows < 0 or args.max_fit_rows == 1 or args.seed < 0:
        parser.error("Fold must be positive, max-fit-rows must be 0 or at least 2, and seed nonnegative.")
    print(prepare(args))


if __name__ == "__main__":
    main()
