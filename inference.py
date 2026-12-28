"""Checkpoint inference and paired calibration evaluation for prior-work models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from Dataloader import (
    GENE_LOCAL_PREPROCESSING,
    LEGACY_PREPROCESSING,
    FoldData,
    GeneFold,
    build_fold_data,
    get_data_loader,
    load_paired_h5ad,
    preprocess_pair,
)
from calibration_method import (
    CALIBRATION_METHODS,
    DEFAULT_CALIBRATION_METHOD,
    ObservedCalibrationAdapter,
    calibration_filename,
    calibration_outputs,
    load_calibration_artifact,
    read_selected_calibration,
    validate_calibration_context,
)
from metric import completion_improvement, score_completion, summarize_gene_metrics, unit_expression
from model import (
    NoiseScheduler,
    SpatialGraphSmoothing,
    build_model,
    checkpoint_attention_architecture,
    build_noise_scheduler,
    get_schedule_jump,
)
from source_flow import TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS, target_spot_partitions
from utils import (
    DEFAULT_SPADIT_EVALUATION_DIR,
    ensure_output_dir,
    load_json,
    resolve_device,
    save_json,
    set_seed,
    sha256_file,
)


DEFAULT_STDIFF_EVALUATION_DIR = Path("results/stDiff_evaluation_full_test")


def model_sample(
    model: torch.nn.Module,
    *,
    device: torch.device,
    dataloader: torch.utils.data.DataLoader,
    total_sample: torch.Tensor,
    time: int,
    is_conditional: bool,
    condition_flag: bool = True,
) -> torch.Tensor:
    """Evaluate a full spatial sample in DataLoader-sized chunks."""

    outputs: list[torch.Tensor] = []
    offset = 0
    for _, condition in dataloader:
        condition = condition.to(device)
        timesteps = torch.full(
            (len(condition),), time, dtype=torch.long, device=device
        )
        sample_chunk = total_sample[offset : offset + len(condition)]
        if is_conditional:
            prediction = model(
                sample_chunk,
                timesteps,
                condition,
                condi_flag=condition_flag,
            )
        else:
            prediction = model(sample_chunk, timesteps, None)
        outputs.append(prediction)
        offset += len(condition)
    if offset != len(total_sample):
        raise RuntimeError(
            f"Inference DataLoader covered {offset} rows, expected {len(total_sample)}."
        )
    return torch.cat(outputs, dim=0)


def sample_stdiff(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    noise_scheduler: NoiseScheduler,
    *,
    mask: np.ndarray,
    ground_truth: np.ndarray,
    device: torch.device,
    num_steps: int,
    sample_shape: tuple[int, int],
    model_pred_type: str = "noise",
    show_progress: bool = True,
    generator: torch.Generator | None = None,
    progress_label: str = "stDiff sampling",
    snapshot_callback: Callable[[int, torch.Tensor], None] | None = None,
) -> np.ndarray:
    """Original stochastic reverse diffusion; optionally observe the post-refill chain states.

    The callback receives the number of completed reverse steps (including zero)
    and the current tensor, which should be treated as read-only.
    """

    model.eval()
    x_t = torch.randn(sample_shape, device=device, generator=generator)
    mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=device)
    gt_tensor = torch.as_tensor(
        ground_truth, dtype=torch.float32, device=device
    )
    x_t = x_t * (1 - mask_tensor) + gt_tensor * mask_tensor
    if snapshot_callback is not None:
        snapshot_callback(0, x_t)

    iterator = tqdm(
        list(range(num_steps))[::-1],
        disable=not show_progress,
        desc=progress_label,
    )
    for time in iterator:
        with torch.no_grad():
            model_output = model_sample(
                model,
                device=device,
                dataloader=dataloader,
                total_sample=x_t,
                time=time,
                is_conditional=True,
            )
            x_t, _ = noise_scheduler.step(
                model_output,
                torch.tensor(time, dtype=torch.long, device=device),
                x_t,
                model_pred_type=model_pred_type,
                generator=generator,
            )
            x_t = x_t * (1.0 - mask_tensor) + mask_tensor * gt_tensor
            if snapshot_callback is not None:
                snapshot_callback(num_steps - time, x_t)
    return x_t.detach().cpu().numpy()


@torch.no_grad()
def sample_spadit(
    model: torch.nn.Module, sc: np.ndarray, missing: np.ndarray, *,
    device: torch.device, batch_size: int, num_steps: int, seed: int,
    show_progress: bool = True, progress_label: str = "SpaDiT sampling",
) -> np.ndarray:
    """Predict complete ST profiles from SC alone, returning [spots, missing genes]."""
    if batch_size < 1 or num_steps < 1:
        raise ValueError("SpaDiT batch size and sampling steps must be positive.")
    model.eval()
    profiles = torch.as_tensor(sc[:, missing].T, dtype=torch.float32, device=device)
    mean = torch.as_tensor(sc.mean(axis=0), dtype=torch.float32, device=device)
    state = torch.randn(
        (len(missing), model.input_size), device=device,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    # The training path is z(t) = (1-t) noise + t data. Euler integration of
    # (x_pred - z)/(1-t) on a uniform grid gives weight 1/(num_steps-step).
    for step in tqdm(range(num_steps), disable=not show_progress, desc=progress_label):
        t = torch.full((len(missing),), step / num_steps, device=device)
        for start in range(0, len(missing), batch_size):
            rows = slice(start, start + batch_size)
            endpoint = model(state[rows], t[rows], profiles[rows], mean)
            state[rows].lerp_(endpoint, 1.0 / (num_steps - step))
    prediction = state.T.cpu().numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite SpaDiT prediction.")
    return prediction


def _extract_into_tensor(
    array: np.ndarray,
    timesteps: torch.Tensor,
    broadcast_shape: torch.Size | tuple[int, ...],
) -> torch.Tensor:
    result = torch.from_numpy(array).to(device=timesteps.device)[timesteps].float()
    while len(result.shape) < len(broadcast_shape):
        result = result[..., None]
    return result.expand(broadcast_shape)


def repaint_inject(
    x_t: torch.Tensor,
    ground_truth: torch.Tensor,
    mask: torch.Tensor,
    noise_scheduler: NoiseScheduler,
    timestep: int,
    *,
    use_cumulative_noise: bool = True,
) -> torch.Tensor:
    """Experimental IMD-T RePaint injection migrated from its sample.py."""

    if use_cumulative_noise:
        weighted_gt = noise_scheduler.get_gt_noised(ground_truth, timestep)
    else:
        timestep_tensor = torch.tensor([timestep], device=x_t.device)
        alpha_cumprod = _extract_into_tensor(
            noise_scheduler.alphas_cumprod.numpy(),
            timestep_tensor.cpu(),
            x_t.shape,
        ).to(x_t.device)
        noise = torch.randn_like(x_t)
        # Kept identical to the experimental prior-work expression.
        weighted_gt = (
            alpha_cumprod**0.5 * ground_truth
            + (1 - alpha_cumprod**0.5) ** 0.5
            * (1 - alpha_cumprod) ** 0.5
            * noise
        )
    return mask * weighted_gt + (1 - mask) * x_t


def sample_imdt(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    noise_scheduler: NoiseScheduler,
    *,
    mask: np.ndarray,
    ground_truth: np.ndarray,
    coordinates: np.ndarray,
    device: torch.device,
    num_steps: int,
    sample_shape: tuple[int, int],
    model_pred_type: str = "noise",
    use_repaint: bool = False,
    repaint_jump: int = 1,
    repaint_start: int = 100,
    use_cumulative_noise: bool = True,
    schedule_jump_params: Mapping[str, Any] | None = None,
    graph_k: int = 6,
    graph_lambda: float = 0.2,
    show_progress: bool = True,
    return_pre_smoothing: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """IMD-T default sampler plus its default-off experimental RePaint path.

    The default path deliberately preserves two upstream behaviours: the
    timestep-pair loop ends after the t=1 reverse step, and SG is calculated at
    every step but is not fed back into the next diffusion state.
    """

    if num_steps < 2:
        raise ValueError("IMD-T sampling requires at least two diffusion steps.")
    model.eval()
    x_t = torch.randn(sample_shape, device=device)
    mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=device)
    gt_tensor = torch.as_tensor(
        ground_truth, dtype=torch.float32, device=device
    )
    x_t = x_t * (1 - mask_tensor) + gt_tensor * mask_tensor

    if use_repaint:
        t_max = num_steps - 1
        alpha = noise_scheduler.alphas_cumprod[
            torch.tensor([t_max])
        ].reshape(-1, 1).to(device)
        gt_noised = alpha**0.5 * gt_tensor + (1 - alpha) ** 0.5 * torch.randn_like(
            x_t
        )
        x_t = mask_tensor * gt_noised + (1 - mask_tensor) * x_t

    # The upstream sample.py resets this cache immediately after initialisation.
    noise_scheduler.reset_gt_noises()
    if schedule_jump_params is None:
        times = list(range(num_steps))[::-1]
    else:
        times = get_schedule_jump(**dict(schedule_jump_params))
    time_pairs = list(zip(times[:-1], times[1:]))
    spatial_graph = SpatialGraphSmoothing(
        coordinates, K=graph_k, device=device
    )

    pre_smoothing: torch.Tensor | None = None
    post_smoothing: torch.Tensor | None = None
    predicted_x0: torch.Tensor | None = None
    iterator = tqdm(
        time_pairs,
        disable=not show_progress,
        desc="IMD-T sampling",
    )
    for previous_time, current_time in iterator:
        timestep = torch.tensor(
            [previous_time], dtype=torch.long, device=device
        )
        forward_jump = current_time > previous_time
        with torch.no_grad():
            if forward_jump and use_repaint and previous_time < repaint_start:
                for _ in range(repaint_jump):
                    x_t = repaint_inject(
                        x_t,
                        gt_tensor,
                        mask_tensor,
                        noise_scheduler,
                        previous_time,
                        use_cumulative_noise=use_cumulative_noise,
                    )
                    model_output = model_sample(
                        model,
                        device=device,
                        dataloader=dataloader,
                        total_sample=x_t,
                        time=previous_time,
                        is_conditional=True,
                    )
                    x_t, predicted_x0 = noise_scheduler.step(
                        model_output,
                        timestep,
                        x_t,
                        model_pred_type=model_pred_type,
                    )
                x_t = noise_scheduler.undo(
                    x_t.clone(), x_t, predicted_x0, timestep
                )
            elif forward_jump:
                x_t = noise_scheduler.undo(x_t.clone(), x_t, None, timestep)
            else:
                if use_repaint and previous_time < repaint_start:
                    x_t = repaint_inject(
                        x_t,
                        gt_tensor,
                        mask_tensor,
                        noise_scheduler,
                        previous_time,
                        use_cumulative_noise=use_cumulative_noise,
                    )
                model_output = model_sample(
                    model,
                    device=device,
                    dataloader=dataloader,
                    total_sample=x_t,
                    time=previous_time,
                    is_conditional=True,
                )
                x_t, predicted_x0 = noise_scheduler.step(
                    model_output,
                    timestep,
                    x_t,
                    model_pred_type=model_pred_type,
                )
                if not use_repaint:
                    x_t = x_t * (1.0 - mask_tensor) + mask_tensor * gt_tensor
                    pre_smoothing = x_t
                    smoothed = (1 - graph_lambda) * x_t + graph_lambda * spatial_graph.SG(
                        x_t
                    )
                    post_smoothing = (
                        smoothed * (1.0 - mask_tensor) + mask_tensor * gt_tensor
                    )
        if show_progress:
            iterator.set_description_str(
                f"IMD-T t={previous_time}->{current_time}"
            )

    if use_repaint:
        # The upstream branch does not define x_scid; returning x_t makes the
        # experimental branch inspectable without changing the default path.
        pre_smoothing = x_t
        post_smoothing = x_t
    if pre_smoothing is None or post_smoothing is None:
        raise RuntimeError("IMD-T sampler did not produce a final sample.")

    final = post_smoothing.detach().cpu().numpy()
    pre = pre_smoothing.detach().cpu().numpy()
    return (final, pre) if return_pre_smoothing else final


def _fold_from_record(record: Mapping[str, Any]) -> GeneFold:
    return GeneFold(
        fold=int(record["fold"]),
        train_indices=np.asarray(record["train_indices"], dtype=np.int64),
        test_indices=np.asarray(record["test_indices"], dtype=np.int64),
        train_genes=tuple(str(value) for value in record["train_genes"]),
        test_genes=tuple(str(value) for value in record["test_genes"]),
    )


@dataclass(frozen=True)
class FoldCalibration:
    adapter: ObservedCalibrationAdapter | None
    spots: np.ndarray
    report: dict


StDiffCalibration = FoldCalibration  # Compatibility with existing stDiff experiments.


def _load_fold_calibrations(
    directories: Sequence[str | Path], method: str, *,
    folds: Sequence[GeneFold], data_info: dict, num_spots: int, translation_alpha: float = 1.0,
) -> dict[int, FoldCalibration]:
    by_fold = {fold.fold: fold for fold in folds}
    genes = np.asarray(data_info["genes"])
    calibrations = {}
    for directory in directories:
        root = Path(directory).expanduser().resolve()
        file_method, metadata, _, definition = load_calibration_artifact(root, method)
        artifact = root / calibration_filename("calibration.json", file_method)
        fold_number = metadata.get("fold")
        if (
            not isinstance(fold_number, int) or isinstance(fold_number, bool)
            or fold_number not in by_fold or fold_number in calibrations
        ):
            raise ValueError(f"Unknown or duplicate fold {fold_number!r} in {artifact}.")
        fold = by_fold[fold_number]
        missing = fold.test_indices
        if (
            not 0 < len(missing) < len(genes) or np.any((missing < 0) | (missing >= len(genes)))
            or len(np.unique(missing)) != len(missing) or tuple(genes[missing]) != fold.test_genes
        ):
            raise ValueError(f"Invalid missing gene list for fold {fold_number}.")
        protocol = metadata.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS)
        if protocol == TARGET_ALL_SPOTS:
            spots = np.arange(num_spots)
        else:
            _, _, spots = target_spot_partitions(
                {
                    "target_spot_protocol": protocol,
                    "train_indices": metadata.get("target_train_indices"),
                    "validation_indices": metadata.get("target_validation_indices"),
                    "target_transfer_spot_indices": metadata.get("target_test_indices"),
                },
                num_spots,
            )
        validate_calibration_context(
            {"target_spot_protocol": protocol, **metadata}, data_info=data_info, fold=fold_number,
            observed_genes=np.delete(genes, missing).tolist(), preprocessing=GENE_LOCAL_PREPROCESSING,
            target_spot_protocol=protocol, test_indices=spots,
        )
        adapter, parameters = read_selected_calibration(definition, metadata, translation_alpha)
        calibrations[fold_number] = FoldCalibration(adapter, spots, {
            "calibration_file": str(artifact),
            "calibration_artifact_method": metadata["method"],
            "target_spot_protocol": protocol,
            **parameters,
        })
    return calibrations


def _evaluate_stdiff_completion(
    model: torch.nn.Module, scheduler: NoiseScheduler, fold: GeneFold, data: FoldData,
    calibration: FoldCalibration, *, seed: int, batch_size: int, num_workers: int,
    num_steps: int, device: torch.device, show_progress: bool,
) -> tuple[dict, list[pd.DataFrame]]:
    observed = data.spatial_condition[calibration.spots]

    def predict(adapter, method):
        values = observed
        if adapter is not None:
            keep = data.mask.astype(bool)
            values = observed.copy()
            mapped = adapter.inverse_condition(torch.from_numpy(observed[:, keep]))
            if not torch.isfinite(mapped).all():
                raise FloatingPointError(f"Nonfinite calibrated stDiff inputs for fold {fold.fold}.")
            values[:, keep] = mapped.numpy()
        loader = get_data_loader(
            values, values, batch_size=batch_size, is_shuffle=False, seed=seed, num_workers=num_workers,
        )
        # Each arm replays the initial draw and the stochastic scheduler steps.
        prediction = sample_stdiff(
            model, loader, scheduler, mask=data.mask, ground_truth=values, device=device,
            num_steps=num_steps, sample_shape=values.shape, show_progress=show_progress,
            generator=torch.Generator(device=device).manual_seed(seed),
            progress_label=f"Fold {fold.fold}, {method}",
        )[:, fold.test_indices]
        return adapter.forward_condition(prediction) if adapter is not None else prediction

    return _paired_completion(fold, data, calibration, seed, predict)


def _paired_completion(
    fold: GeneFold, data: FoldData, calibration: FoldCalibration, seed: int,
    predict: Callable[[ObservedCalibrationAdapter | None, str], np.ndarray],
) -> tuple[dict, list[pd.DataFrame]]:
    spots, adapter = calibration.spots, calibration.adapter
    truth = unit_expression(data.spatial_expression[np.ix_(spots, fold.test_indices)])

    def sample_and_score(mapping, method):
        prediction = predict(mapping, method)
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite predictions for fold {fold.fold}, {method}.")
        return score_completion(truth, unit_expression(prediction), genes=fold.test_genes)

    identity = sample_and_score(None, "source_identity")
    calibrated = sample_and_score(adapter, "source_mmd") if adapter is not None else identity

    scores_by_method = {"source_identity": identity, "source_mmd": calibrated}
    report = {
        "fold": fold.fold,
        "sample_seed": seed,
        "evaluated_spots": len(spots),
        "evaluated_spot_indices": spots.tolist(),
        "missing_genes": list(fold.test_genes),
        **calibration.report,
        **_completion_statistics(scores_by_method),
    }
    tables = [
        scores.assign(fold=fold.fold, method=method).reset_index()
        for method, (_, scores) in scores_by_method.items()
    ]
    return report, tables


def _completion_statistics(by_method: Mapping[str, tuple[float, pd.DataFrame]]) -> dict:
    return {
        "by_method": [
            {"method": name, "mse": mse, "gene_metrics": summarize_gene_metrics(scores)}
            for name, (mse, scores) in by_method.items()
        ],
        "paired_source_mmd_vs_identity": completion_improvement(
            by_method["source_mmd"], by_method["source_identity"],
        ),
    }


def _combined_statistics(reports: list[dict], scores: pd.DataFrame) -> dict:
    """Pool squared errors by entry count and pair gene scores within each fold."""
    counts = [r["evaluated_spots"] * len(r["missing_genes"]) for r in reports]
    mse = pd.DataFrame([{row["method"]: row["mse"] for row in r["by_method"]} for r in reports])
    metrics = scores.set_index(["method", "fold", "gene"])
    return _completion_statistics({
        name: (float(np.average(mse[name], weights=counts)), metrics.loc[name])
        for name in mse
    })


def _evaluate_spadit_completion(
    model: torch.nn.Module, fold: GeneFold, data: FoldData, calibration: FoldCalibration,
    *, seed: int, batch_size: int, num_steps: int, device: torch.device, show_progress: bool,
) -> tuple[dict, list[pd.DataFrame]]:
    def predict(adapter, method):
        # Both the gene profile and the global condition come from the same
        # SC reference. The trained decoder already predicts in ST coordinates.
        sc = data.spatial_condition
        if adapter is not None:
            sc = adapter.forward_condition(sc)
            if not np.isfinite(sc).all():
                raise FloatingPointError(f"Nonfinite calibrated SC inputs for fold {fold.fold}.")
        prediction = sample_spadit(
            model, sc, fold.test_indices, device=device, batch_size=batch_size, num_steps=num_steps,
            seed=seed, show_progress=show_progress, progress_label=f"Fold {fold.fold}, {method}",
        )
        return prediction[calibration.spots]

    return _paired_completion(fold, data, calibration, seed, predict)


def _save_completion_report(destination: Path, method: str, summary: dict, scores: pd.DataFrame) -> None:
    with calibration_outputs(destination, method, "gene_metrics.csv", "completion_summary.json") as (
        csv_path, json_path,
    ):
        scores.to_csv(csv_path, index=False)
        save_json(summary, json_path)
    summary_name = calibration_filename("completion_summary.json", method)
    print(f"Gene completion metrics saved to {destination / summary_name}.")


def run_inference(
    *,
    checkpoint_dir: str | Path,
    output_dir: str | Path | None = None,
    sc_path: str | Path | None = None,
    spatial_path: str | Path | None = None,
    device: str | torch.device | None = None,
    inference_seed: int = 1202,
    batch_size: int | None = None,
    use_repaint: bool = False,
    repaint_params: Mapping[str, Any] | None = None,
    show_progress: bool = True,
    allow_existing: bool = False,
    calibration_dirs: Sequence[str | Path] = (),
    calibration_method: str = DEFAULT_CALIBRATION_METHOD,
    translation_alpha: float = 1.0,
) -> pd.DataFrame:
    """Generate predictions, or evaluate paired completion on prepared folds."""

    if translation_alpha != 1 and (not calibration_dirs or calibration_method != "translation"):
        raise ValueError("--translation-alpha requires a prepared Translation calibration.")
    checkpoints_path = Path(checkpoint_dir).expanduser().resolve()
    training_dir = checkpoints_path.parent
    experiment_path = training_dir / "experiment.json"
    fold_path = training_dir / "gene_folds.json"
    data_info_path = training_dir / "data_info.json"
    for required in (experiment_path, fold_path, data_info_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required training metadata not found: {required}")

    experiment = load_json(experiment_path)
    if experiment.get("training_domain", "source") != "source":
        raise ValueError("Use experiment_b.py to evaluate supervised target stDiff references on held-out spots.")
    data_info = load_json(data_info_path)
    fold_records = load_json(fold_path)
    method = str(experiment["method"]).lower()
    preprocessing = experiment.get("preprocessing", LEGACY_PREPROCESSING)
    if calibration_dirs and (
        method not in ("stdiff", "spadit") or preprocessing != GENE_LOCAL_PREPROCESSING
        or calibration_method not in CALIBRATION_METHODS
    ):
        raise ValueError("Paired evaluation requires gene-local stDiff or SpaDiT and a pointwise calibration.")
    if method == "spadit" and use_repaint:
        raise ValueError("RePaint is only available for IMD-T.")
    settings = experiment["settings"]
    # Runs created before this setting always augmented the source.
    augment_source = settings.get("augment_source", True)
    model_config = experiment["model"]
    resolved_device = resolve_device(device or experiment.get("device"))

    sc_file = Path(sc_path or data_info["sc_h5ad"])
    spatial_file = Path(spatial_path or data_info["spatial_h5ad"])
    if sha256_file(sc_file) != data_info["sc_sha256"]:
        raise ValueError("scRNA H5AD hash differs from the training input.")
    if sha256_file(spatial_file) != data_info["spatial_sha256"]:
        raise ValueError("Spatial H5AD hash differs from the training input.")

    adata_seq, adata_spatial = load_paired_h5ad(
        sc_file,
        spatial_file,
        require_spatial_coords=(method == "imdt"),
    )
    prepared = preprocess_pair(
        adata_seq,
        adata_spatial,
        method=method,
        augment_source=augment_source,
        noise_std=float(settings["noise_std"]),
        leiden_resolution=float(settings["leiden_resolution"]),
        leiden_random_state=int(settings["split_seed"]),
        preprocessing=preprocessing,
    )
    if prepared.genes.tolist() != data_info["genes"]:
        raise ValueError("Gene order differs from training metadata.")

    folds = [_fold_from_record(record) for record in fold_records]
    calibrations = {}
    if calibration_dirs:
        calibrations = _load_fold_calibrations(
            calibration_dirs, calibration_method, folds=folds, data_info=data_info,
            num_spots=len(prepared.spatial_array), translation_alpha=translation_alpha,
        )
        folds = [fold for fold in folds if fold.fold in calibrations]
        checkpoint_files = [checkpoints_path / f"fold_{fold.fold:02d}.pt" for fold in folds]
        for checkpoint_file in checkpoint_files:
            if not checkpoint_file.is_file():
                raise FileNotFoundError(f"Required {method} checkpoint not found: {checkpoint_file}")
    else:
        checkpoint_files = sorted(checkpoints_path.glob("fold_*.pt"))
        if len(checkpoint_files) != len(folds):
            raise FileNotFoundError(
                f"Expected {len(folds)} fold checkpoints, found {len(checkpoint_files)}."
            )

    run_dir = DEFAULT_SPADIT_EVALUATION_DIR / training_dir.name if method == "spadit" else training_dir
    destination = Path(output_dir or (run_dir / "inference"))
    fold_destinations = {}
    if calibrations and output_dir is None:
        evaluation_root = DEFAULT_SPADIT_EVALUATION_DIR if method == "spadit" else DEFAULT_STDIFF_EVALUATION_DIR
        root = evaluation_root / "completion_metrics"
        dataset, split_seed = experiment["dataset"], settings["split_seed"]
        fold_destinations = {
            fold.fold: ensure_output_dir(
                root / f"{dataset}_seed{split_seed}_fold{fold.fold}", allow_existing=allow_existing,
            )
            for fold in folds
        }
    else:
        destination = ensure_output_dir(destination, allow_existing=allow_existing)
    set_seed(inference_seed)
    all_predictions = None if calibrations else np.zeros_like(prepared.spatial_array, dtype=np.float32)
    all_pre_sg = (
        np.zeros_like(prepared.spatial_array, dtype=np.float32)
        if method == "imdt"
        else None
    )
    loader_batch_size = int(settings["batch_size"] if batch_size is None else batch_size)
    num_workers = int(settings["num_workers"])
    diffusion_steps = int(settings["diffusion_steps"])

    checkpoint_hashes: dict[str, str] = {}
    completion_reports = []
    completion_tables = []
    run_architecture = None
    for fold, checkpoint_file in zip(folds, checkpoint_files):
        checkpoint = torch.load(
            checkpoint_file,
            map_location="cpu",
            weights_only=False,
        )
        if int(checkpoint["fold"]) != fold.fold:
            raise ValueError(f"Fold mismatch in {checkpoint_file}.")
        if checkpoint["method"] != method:
            raise ValueError(f"Method mismatch in {checkpoint_file}.")
        checkpoint_settings = checkpoint.get("training_settings", {})
        if checkpoint_settings.get("augment_source", True) != augment_source:
            raise ValueError(f"Source augmentation mismatch in {checkpoint_file}.")
        if list(checkpoint["genes"]) != prepared.genes.tolist():
            raise ValueError(f"Gene identity mismatch in {checkpoint_file}.")
        architecture = checkpoint_attention_architecture(method, model_config, checkpoint)
        if run_architecture is not None and run_architecture != architecture:
            raise ValueError(f"Mixed attention architectures in {checkpoints_path}.")
        run_architecture = architecture

        fold_data = build_fold_data(prepared, fold, method=method)
        complete = checkpoint.get("epoch") == settings["epochs"]
        if method == "stdiff":
            from stdiff_protocol import completed_stdiff_epoch
            complete = completed_stdiff_epoch(checkpoint, settings["epochs"])
        if (calibrations or method == "spadit") and (
            not np.array_equal(checkpoint.get("mask"), fold_data.mask)
            or not np.array_equal(checkpoint.get("test_indices"), fold.test_indices)
            or not complete
            or checkpoint_settings.get("diffusion_steps") != diffusion_steps
        ):
            raise ValueError(f"Checkpoint training settings or gene mask differ in {checkpoint_file}.")
        if method == "spadit" and checkpoint["model_config"] != model_config:
            raise ValueError(f"SpaDiT model configuration differs in {checkpoint_file}.")
        model = build_model(method, **dict(model_config, architecture=architecture)).to(resolved_device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint
        checkpoint_hashes[checkpoint_file.name] = sha256_file(checkpoint_file)

        options = dict(
            seed=inference_seed + fold.fold - 1, batch_size=loader_batch_size, num_steps=diffusion_steps,
            device=resolved_device, show_progress=show_progress,
        )
        scheduler = None if method == "spadit" else build_noise_scheduler(method, diffusion_steps)
        if calibrations:
            if method == "spadit":
                fold_report, tables = _evaluate_spadit_completion(
                    model, fold, fold_data, calibrations[fold.fold], **options,
                )
            else:
                fold_report, tables = _evaluate_stdiff_completion(
                    model, scheduler, fold, fold_data, calibrations[fold.fold], num_workers=num_workers, **options,
                )
            completion_reports.append(fold_report)
            completion_tables.extend(tables)
            continue

        if method == "spadit":
            all_predictions[:, fold.test_indices] = sample_spadit(
                model, fold_data.spatial_condition, fold.test_indices, **options,
            )
            continue

        inference_loader = get_data_loader(
            fold_data.spatial_ground_truth,
            fold_data.spatial_condition,
            batch_size=loader_batch_size,
            is_shuffle=False,
            seed=inference_seed,
            num_workers=num_workers,
        )

        if method == "stdiff":
            fold_prediction = sample_stdiff(
                model,
                inference_loader,
                scheduler,
                mask=fold_data.mask,
                ground_truth=fold_data.spatial_ground_truth,
                device=resolved_device,
                num_steps=diffusion_steps,
                sample_shape=prepared.spatial_array.shape,
                show_progress=show_progress,
            )
        else:
            params = dict(repaint_params or {})
            fold_prediction, fold_pre_sg = sample_imdt(
                model,
                inference_loader,
                scheduler,
                mask=fold_data.mask,
                ground_truth=fold_data.spatial_ground_truth,
                coordinates=prepared.coordinates,
                device=resolved_device,
                num_steps=diffusion_steps,
                sample_shape=prepared.spatial_array.shape,
                use_repaint=use_repaint,
                repaint_jump=int(params.get("repaint_jump", 1)),
                repaint_start=int(params.get("repaint_start", 100)),
                use_cumulative_noise=bool(
                    params.get("use_cumulative_noise", True)
                ),
                schedule_jump_params=params.get("schedule_jump_params"),
                graph_k=int(params.get("graph_k", 6)),
                graph_lambda=float(params.get("graph_lambda", 0.2)),
                show_progress=show_progress,
                return_pre_smoothing=True,
            )
            all_pre_sg[:, fold.test_indices] = fold_pre_sg[:, fold.test_indices]

        all_predictions[:, fold.test_indices] = fold_prediction[:, fold.test_indices]

    if calibrations:
        scores = pd.concat(completion_tables, ignore_index=True)
        summary = {
            "method": method,
            "architecture": run_architecture,
            "preprocessing": preprocessing,
            "calibration_method": calibration_method,
            "checkpoint_dir": str(checkpoints_path),
            "checkpoint_sha256": checkpoint_hashes,
            "sc_sha256": data_info["sc_sha256"],
            "spatial_sha256": data_info["spatial_sha256"],
            "split_seed": settings["split_seed"],
            "device": str(resolved_device),
            "inference_seed": inference_seed,
            "batch_size": loader_batch_size,
            "diffusion_steps": diffusion_steps,
            "prediction_range": [0, 1],
        }
        if method == "spadit":
            summary["calibration_scope"] = "sc_input_only"
            summary["algorithm_notes"] = experiment["algorithm_notes"]
        if fold_destinations:
            for report in completion_reports:
                fold_number = report["fold"]
                checkpoint_name = f"fold_{fold_number:02d}.pt"
                checkpoint_hash = checkpoint_hashes[checkpoint_name]
                calibration_file = Path(report["calibration_file"])
                fold_summary = {
                    **summary,
                    **report,
                    "settings": {
                        "fold": fold_number,
                        "seed": inference_seed,
                        "batch_size": loader_batch_size,
                        "diffusion_steps": diffusion_steps,
                        "checkpoint_dir": str(checkpoints_path),
                        "calibration_dir": str(calibration_file.parent),
                    },
                    "calibration_file": calibration_file.name,
                    "checkpoint_sha256": {checkpoint_name: checkpoint_hash},
                    "source_identity_inputs": {
                        "checkpoint_sha256": checkpoint_hash,
                        "sc_sha256": data_info["sc_sha256"],
                        "spatial_sha256": data_info["spatial_sha256"],
                        "device": str(resolved_device),
                    },
                    "test_spots": report["evaluated_spots"],
                    "endpoint_evaluation_draws": 1,
                    "by_method": [dict(row, target_seed=None) for row in report["by_method"]],
                }
                fold_scores = scores.loc[scores["fold"] == fold_number].drop(columns="fold").assign(target_seed=pd.NA)
                _save_completion_report(fold_destinations[fold_number], calibration_method, fold_summary, fold_scores)
        else:
            summary["overall"] = _combined_statistics(completion_reports, scores)
            _save_completion_report(
                destination, calibration_method, dict(summary, folds=completion_reports), scores,
            )
        return scores

    prediction = unit_expression(all_predictions) if method == "spadit" else (all_predictions + 1.0) / 2.0
    prediction_frame = pd.DataFrame(
        prediction,
        index=adata_spatial.obs_names.copy(),
        columns=prepared.genes,
    )
    prediction_frame.to_csv(destination / "prediction.csv", index=True)
    prediction_adata = adata_spatial.copy()
    prediction_adata.X = prediction.astype(np.float32)
    prediction_adata.write_h5ad(destination / "prediction.h5ad")

    if all_pre_sg is not None:
        pre_sg = (all_pre_sg + 1.0) / 2.0
        pd.DataFrame(
            pre_sg,
            index=adata_spatial.obs_names.copy(),
            columns=prepared.genes,
        ).to_csv(destination / "prediction_pre_sg.csv", index=True)

    save_json(
        {
            "method": method,
            "architecture": run_architecture,
            "checkpoint_dir": str(checkpoints_path),
            "checkpoint_sha256": checkpoint_hashes,
            "augment_source": augment_source,
            "inference_seed": inference_seed,
            "batch_size": loader_batch_size,
            "use_repaint": use_repaint,
            "repaint_params": dict(repaint_params or {}),
            "prediction_shape": list(prediction_frame.shape),
            "prediction_sha256": sha256_file(destination / "prediction.csv"),
        },
        destination / "inference.json",
    )
    return prediction_frame


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument(
        "--output-dir",
        help="Combine selected folds here or override the regular inference directory. "
             f"SpaDiT defaults to {DEFAULT_SPADIT_EVALUATION_DIR} with completion_metrics/ "
             "for paired reports and <run>/inference/ for predictions.",
    )
    parser.add_argument("--sc-path", default=None)
    parser.add_argument("--spatial-path", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1202)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--completion-metrics", action="store_true",
        help="Compare frozen predictions with calibration (stDiff: ST input/output, SpaDiT: SC input only).",
    )
    parser.add_argument("--calibration-dir", nargs="+", help="Prepared calibration directories, one per evaluated fold.")
    parser.add_argument(
        "--calibration-method", "--calibration_method", choices=tuple(CALIBRATION_METHODS),
        default=DEFAULT_CALIBRATION_METHOD,
    )
    parser.add_argument("--translation-alpha", "--alpha", type=float, default=1.0)
    parser.add_argument("--use-repaint", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.completion_metrics != bool(args.calibration_dir):
        parser.error("--completion-metrics and --calibration-dir must be provided together.")
    run_inference(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        sc_path=args.sc_path,
        spatial_path=args.spatial_path,
        device=args.device,
        inference_seed=args.seed,
        batch_size=args.batch_size,
        use_repaint=args.use_repaint,
        show_progress=not args.no_progress,
        allow_existing=args.allow_existing,
        calibration_dirs=args.calibration_dir or (),
        calibration_method=args.calibration_method,
        translation_alpha=args.translation_alpha,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "model_sample",
    "repaint_inject",
    "run_inference",
    "sample_imdt",
    "sample_spadit",
    "sample_stdiff",
]
