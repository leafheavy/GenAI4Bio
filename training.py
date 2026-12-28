"""Training entry point shared by stDiff, IMD-T and SpaDiT."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from Dataloader import (
    DEFAULT_DATA_ROOT,
    GENE_LOCAL_PREPROCESSING,
    LEGACY_PREPROCESSING,
    PreparedData,
    build_fold_data,
    build_gene_folds,
    fold_records,
    get_data_loader,
    load_paired_h5ad,
    preprocess_pair,
    resolve_dataset_paths,
)
from model import (
    BATCH_ATTENTION,
    GENE_ATTENTION,
    build_model,
    build_noise_scheduler,
    resolve_attention_architecture,
)
from utils import (
    ensure_output_dir,
    environment_snapshot,
    load_json,
    resolve_device,
    save_json,
    set_seed,
    sha256_file,
)


STDIFF_DEFAULT_LR = 0.00016046744893538737
IMDT_DEFAULT_LR = 1e-6
DEFAULT_SPADIT_TRAINING_DIR = Path("results/spaDiT")
SPADIT_DEFAULTS = dict(
    batch_size=64, hidden_size=256, depth=16, learning_rate=1e-4,
    epochs=1000, diffusion_steps=100, model_seed=3407,
)


@dataclass(frozen=True)
class TrainSettings:
    batch_size: int = 512
    hidden_size: int = 1024
    depth: int = 6
    num_heads: int = 16
    mlp_ratio: float = 4.0
    diffusion_steps: int = 1500
    epochs: int = 900
    learning_rate: float | None = None
    noise_std: float = 10.0
    n_splits: int = 5
    split_seed: int = 0
    model_seed: int = 1202
    leiden_resolution: float = 0.4
    num_workers: int = 0
    show_progress: bool = True
    deterministic: bool = False
    make_plots: bool = True
    augment_source: bool = False
    validation_num_noise_samples: int = 16
    validation_batch_size: int = 32

    @classmethod
    def from_mapping(
        cls,
        method: str,
        values: Mapping[str, Any] | None,
        *,
        architecture: str | None = None,
    ) -> "TrainSettings":
        architecture = resolve_attention_architecture(method, architecture)
        payload = dict(values or {})
        defaults = SPADIT_DEFAULTS if method.lower() == "spadit" else dict(
            batch_size=8 if architecture == GENE_ATTENTION else cls.batch_size,
            hidden_size=256 if architecture == GENE_ATTENTION else cls.hidden_size,
            learning_rate=STDIFF_DEFAULT_LR if method.lower() == "stdiff" else IMDT_DEFAULT_LR,
            epochs=cls.epochs, diffusion_steps=cls.diffusion_steps, depth=cls.depth,
        )
        for key, default in defaults.items():
            if payload.get(key) is None:
                payload[key] = default
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise TypeError(f"Unknown training parameters: {sorted(unknown)}")
        settings = cls(**payload)
        if settings.diffusion_steps < 2:
            raise ValueError("diffusion_steps must be at least 2.")
        if settings.epochs < 1:
            raise ValueError("epochs must be positive.")
        if settings.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if min(settings.validation_num_noise_samples, settings.validation_batch_size) < 1:
            raise ValueError("Validation draw count and batch size must be positive.")
        if settings.depth < 1:
            raise ValueError("depth must be positive.")
        return settings


def _plot_training_history(history: pd.DataFrame, *, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    required = {"epoch", "loss"}
    if not required.issubset(history.columns):
        raise ValueError(f"Training history must contain {sorted(required)}.")
    fig, ax = plt.subplots(figsize=(8, 5))
    if "fold" in history:
        for fold, frame in history.groupby("fold", sort=True):
            ax.plot(frame["epoch"], frame["loss"], label=f"fold {fold}")
        ax.legend(frameon=False, ncol=2)
    else:
        ax.plot(history["epoch"], history["loss"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title("Training history")
    sns.despine(ax=ax)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _spadit_loss(
    model: nn.Module, spatial: torch.Tensor, sc: torch.Tensor, sc_mean: torch.Tensor,
) -> torch.Tensor:
    """SpaDiT_NewCodeNewExamples x_pred objective on the observed gene fold."""
    t = torch.rand(len(spatial), 1, device=spatial.device) * 0.90 + 0.05
    state = torch.lerp(torch.randn_like(spatial), spatial, t)
    sc_state = torch.lerp(torch.randn_like(sc), sc, t)
    prediction = model(state, t[:, 0], sc_state, sc_mean)
    # SparseWeightedLoss without a second entry mask. Raw zeros map to -1.
    weights = 1.0 + 2.0 * (spatial > -1.0)
    squared_error = (prediction - spatial).square()
    # Both velocities subtract the same state and divide by the time remaining.
    return (weights * squared_error * (0.7 + 0.3 / (1.0 - t).square())).sum() / weights.sum()


def _diffusion_loss(
    model: nn.Module, scheduler, expression: torch.Tensor, condition: torch.Tensor, mask: torch.Tensor | None,
) -> torch.Tensor:
    """stDiff masks observed genes. IMD-T trains on all genes."""
    noise = torch.randn_like(expression)
    timesteps = torch.randint(1, scheduler.num_timesteps, (len(expression),), device="cpu")
    noisy = scheduler.add_noise(expression, noise, timesteps)
    if mask is not None:
        noisy = noisy * (1 - mask) + expression * mask
    prediction = model(noisy, t=timesteps.to(expression.device), y=condition)
    if mask is not None:
        prediction, noise = prediction * (1 - mask), noise * (1 - mask)
    return nn.functional.mse_loss(prediction, noise)


def train_one_fold(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    *,
    method: str,
    mask: np.ndarray,
    learning_rate: float,
    epochs: int,
    diffusion_steps: int,
    device: torch.device,
    show_progress: bool = True,
    sc_mean: np.ndarray | None = None,
    validation_loader=None, validation_seed: int = 0,
) -> tuple[list[dict[str, float | int]], torch.optim.Optimizer]:
    """Run one gene fold with the method-specific objective."""

    method_key = method.lower()
    spadit = method_key == "spadit"
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01 if spadit else 0
    )
    if spadit:
        if sc_mean is None:
            raise ValueError("SpaDiT requires the per-gene mean of the complete SC reference.")
        reference = torch.as_tensor(sc_mean, dtype=torch.float32, device=device)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=learning_rate * 0.01,
        )
    else:
        noise_scheduler = build_noise_scheduler(method_key, diffusion_steps)
        mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=device) if method_key == "stdiff" else None
    history: list[dict[str, float | int]] = []
    epoch_iterator = (
        tqdm(range(epochs), ncols=100, desc=f"train {method_key}")
        if show_progress
        else range(epochs)
    )
    best_loss = float("inf")
    best_state = None
    for epoch in epoch_iterator:
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for expression, condition in dataloader:
            expression = expression.float().to(device)
            condition = condition.to(device, dtype=torch.long if method_key == "imdt" else torch.float32)
            optimizer.zero_grad(set_to_none=True)
            if spadit:
                loss = _spadit_loss(model, expression, condition, reference)
            else:
                loss = _diffusion_loss(model, noise_scheduler, expression, condition, mask_tensor)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            batch_count += 1

        if batch_count == 0:
            raise RuntimeError("The training DataLoader produced no batches.")
        if spadit:
            lr_scheduler.step()
        epoch_loss /= batch_count
        history.append({"epoch": epoch + 1, "loss": epoch_loss})
        if validation_loader is not None:
            value = _stdiff_validation_loss(
                model, validation_loader, noise_scheduler, mask_tensor, device, validation_seed,
            )
            if not np.isfinite([epoch_loss, value]).all():
                raise FloatingPointError("Nonfinite stDiff training or validation loss.")
            history[-1]["validation_loss"] = value
            if value < best_loss:
                best_loss = value
                best_epoch = epoch + 1
                best_state = deepcopy((model.state_dict(), optimizer.state_dict()))
        if show_progress:
            epoch_iterator.set_postfix_str(f"loss:{epoch_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state[0])
        optimizer.load_state_dict(best_state[1])
        for row in history:
            row["selected_checkpoint"] = int(row["epoch"] == best_epoch)
    return history, optimizer


@torch.no_grad()
def _stdiff_validation_loss(model, loader, scheduler, mask, device, seed):
    """Replay the same validation noise every epoch without changing training randomness."""
    model.eval()
    total = 0.0
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        for expression, condition in loader:
            loss = _diffusion_loss(model, scheduler, expression.to(device), condition.to(device), mask)
            total += loss.item() * len(expression)
    return total / len(loader.dataset)


@torch.no_grad()
def _stdiff_performance(model, expression, condition, train_mean, fold, mask, names, genes, settings, device, loss):
    from inference import sample_stdiff
    from source_flow import score_validation_draws

    scheduler = build_noise_scheduler("stdiff", settings.diffusion_steps)
    seed = settings.model_seed + 20_000 + fold.fold
    generator = torch.Generator(device=device).manual_seed(seed)
    draws, batch = settings.validation_num_noise_samples, settings.validation_batch_size
    batches = tuple((None, c.to(device)) for c in torch.from_numpy(condition).split(batch))
    total = np.zeros_like(expression, dtype=np.float64)
    for _ in range(draws):
        total += sample_stdiff(
            model, batches, scheduler, mask=mask, ground_truth=condition, device=device,
            num_steps=settings.diffusion_steps, sample_shape=expression.shape,
            show_progress=False, generator=generator,
        )
    metrics = score_validation_draws(
        torch.from_numpy((total / draws).astype(np.float32)), torch.from_numpy(expression),
        torch.as_tensor(fold.test_indices), torch.from_numpy(train_mean), genes, names,
        validation_loss=loss, num_noise_samples=draws, batch_size=batch,
    )
    return dict(metrics, validation_loss=loss, diffusion_steps=settings.diffusion_steps, seed=seed)


def _resolve_input_paths(
    dataset: str | int,
    data_root: str | Path,
    sc_path: str | Path | None,
    spatial_path: str | Path | None,
) -> tuple[Path, Path, str]:
    if (sc_path is None) != (spatial_path is None):
        raise ValueError("sc_path and spatial_path must be provided together.")
    resolved = resolve_dataset_paths(dataset, data_root)
    if sc_path is not None and spatial_path is not None:
        return Path(sc_path), Path(spatial_path), resolved.dataset
    return resolved.sc_h5ad, resolved.spatial_h5ad, resolved.dataset


def _imdt_classes(prepared: PreparedData) -> int:
    if prepared.seq_labels is None or prepared.spatial_labels is None:
        raise ValueError("IMD-T preprocessing did not produce Leiden labels.")
    classes = int(len(np.unique(prepared.seq_labels)))
    if prepared.spatial_labels.size and int(prepared.spatial_labels.max()) >= classes:
        raise ValueError(
            "Spatial Leiden code exceeds the scRNA embedding range: "
            f"max spatial code={int(prepared.spatial_labels.max())}, classes={classes}."
        )
    return classes


def train_experiment(
    method: str,
    *,
    output_dir: str | Path | None = None,
    dataset: str | int | None = None,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    sc_path: str | Path | None = None,
    spatial_path: str | Path | None = None,
    seed: int | None = None,
    train_params: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    allow_existing: bool = False,
    architecture: str | None = None,
    training_domain: str = "source",
    source_run_dir: str | Path | None = None,
    allow_failed_performance: bool = False,
    fold: int | None = None,
) -> Path:
    """Train all gene folds and save portable, structured checkpoints."""

    method_key = method.strip().lower()
    target_training = training_domain == "target"
    if training_domain not in ("source", "target") or (target_training and method_key != "stdiff"):
        raise ValueError("Supervised target training is available for stDiff.")
    if target_training != (source_run_dir is not None):
        raise ValueError("Provide --source-run-dir for supervised target stDiff training.")
    reference = None
    if target_training:
        from source_flow import TARGET_HELD_OUT_SPOTS
        from source_flow_training import _atomic_torch_save, split_target_spots
        from stdiff_protocol import load_stdiff_checkpoint, read_stdiff_metadata

        reference = read_stdiff_metadata(source_run_dir, "source")
    settings_values = {}
    if reference is not None:
        source_settings = reference.experiment["settings"]
        settings_values.update({
            key: value for key, value in source_settings.items()
            if key in TrainSettings.__dataclass_fields__
        })
        settings_values["augment_source"] = False
        architecture = architecture or reference.experiment["model"].get("architecture", GENE_ATTENTION)
        dataset = dataset if dataset is not None else reference.data_info["dataset"]
        if sc_path is None and spatial_path is None:
            sc_path, spatial_path = reference.data_info["sc_h5ad"], reference.data_info["spatial_h5ad"]
    architecture = resolve_attention_architecture(method_key, architecture)
    settings_values.update({key: value for key, value in (train_params or {}).items() if value is not None})
    if seed is not None and (train_params or {}).get("split_seed") is None:
        settings_values["split_seed"] = seed
    if target_training and (settings_values.get("augment_source") or architecture != GENE_ATTENTION):
        raise ValueError("Target training uses unaugmented ST spots and gene attention.")
    settings = TrainSettings.from_mapping(
        method_key, settings_values, architecture=architecture
    )
    if reference is not None and any(
        getattr(settings, key) != source_settings[key] for key in ("n_splits", "split_seed", "diffusion_steps")
    ):
        raise ValueError("Target stDiff must share the source gene split and diffusion schedule.")
    if settings.split_seed < 0 or settings.model_seed < 0:
        raise ValueError("Split and model seeds must be nonnegative.")
    sc_file, spatial_file, dataset_name = _resolve_input_paths(
        dataset if dataset is not None else "dataset5", data_root, sc_path, spatial_path
    )
    if output_dir is None:
        if method_key != "spadit":
            raise ValueError(f"--output-dir is required for {method_key}.")
        output_dir = DEFAULT_SPADIT_TRAINING_DIR / f"{dataset_name}_seed{settings.split_seed}"
    resolved_device = resolve_device(device)
    run_dir = ensure_output_dir(output_dir, allow_existing=allow_existing)
    existing_experiment_path = run_dir / "experiment.json"
    if existing_experiment_path.is_file():
        existing = load_json(existing_experiment_path)
        if existing.get("training_domain", "source") != training_domain:
            raise ValueError("Choose a separate output directory for source and target training.")
        if existing.get("preprocessing", LEGACY_PREPROCESSING) != GENE_LOCAL_PREPROCESSING:
            raise ValueError("Existing run uses legacy preprocessing; choose a new output directory.")
        existing_settings = existing.get("settings", {})
        existing_augmentation = existing_settings.get("augment_source", True)
        existing_offset = existing_settings.get("noise_std", TrainSettings.noise_std)
        if existing_augmentation != settings.augment_source or (
            settings.augment_source and existing_offset != settings.noise_std
        ):
            raise ValueError(
                "Existing run uses different source augmentation settings; "
                "choose a new output directory."
            )
        existing_architecture = existing.get("model", {}).get("architecture")
        if existing_architecture is None and existing.get("method") == "imdt":
            existing_architecture = BATCH_ATTENTION
        if existing.get("method") != method_key or existing_architecture != architecture:
            raise ValueError(
                "Existing run has different or unrecorded model architecture; "
                "choose a new output directory."
            )
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    adata_seq, adata_spatial = load_paired_h5ad(
        sc_file,
        spatial_file,
        require_spatial_coords=(method_key == "imdt"),
    )
    prepared = preprocess_pair(
        adata_seq,
        adata_spatial,
        method=method_key,
        augment_source=settings.augment_source,
        noise_std=settings.noise_std,
        leiden_resolution=settings.leiden_resolution,
        leiden_random_state=settings.split_seed,
        preprocessing=GENE_LOCAL_PREPROCESSING,
    )
    folds = build_gene_folds(
        prepared.genes,
        n_splits=settings.n_splits,
        random_state=settings.split_seed,
    )
    selected_folds = folds if fold is None else [item for item in folds if item.fold == fold]
    if not selected_folds:
        raise ValueError(f"Expected fold between 1 and {len(folds)}.")
    classes = _imdt_classes(prepared) if method_key == "imdt" else 6

    data_info = {
        "dataset": dataset_name,
        "sc_h5ad": str(sc_file),
        "spatial_h5ad": str(spatial_file),
        "sc_sha256": sha256_file(sc_file),
        "spatial_sha256": sha256_file(spatial_file),
        "sc_shape_raw": list(adata_seq.shape),
        "spatial_shape_raw": list(adata_spatial.shape),
        "sc_shape_after_augmentation": list(prepared.seq_array.shape),
        "genes": prepared.genes.tolist(),
    }
    if method_key == "imdt":
        data_info["sc_leiden_classes"] = classes
        data_info["spatial_leiden_classes"] = int(
            len(np.unique(prepared.spatial_labels))
        )
    experiment = {
        "method": method_key,
        "preprocessing": GENE_LOCAL_PREPROCESSING,
        "dataset": dataset_name,
        "output_dir": str(run_dir),
        "device": str(resolved_device),
        "settings": asdict(settings),
        "model": {
            "architecture": architecture,
            "input_size": int(prepared.spatial_array.shape[1]),
            "hidden_size": settings.hidden_size,
            "depth": settings.depth,
            "num_heads": settings.num_heads,
            "classes": classes,
            "mlp_ratio": settings.mlp_ratio,
        },
        "environment": environment_snapshot(),
        "algorithm_notes": {
            "stdiff_masked_loss": method_key == "stdiff",
            "imdt_full_gene_loss": method_key == "imdt",
            "imdt_default_repaint": False if method_key == "imdt" else None,
        },
    }
    if method_key == "stdiff":
        experiment["algorithm_notes"]["checkpoint_selection"] = f"best_{training_domain}_validation_loss"
    if reference is not None:
        if (
            any(data_info[key] != reference.data_info[key] for key in ("sc_sha256", "spatial_sha256", "genes"))
            or fold_records(folds) != reference.folds
        ):
            raise ValueError("Target stDiff input files or gene folds differ from the source run.")
        reference_config = None
        for item in selected_folds:
            source_checkpoint, source_config = load_stdiff_checkpoint(reference, item.fold)
            if any(source_config.get(key) != experiment["model"][key] for key in (
                "architecture", "input_size", "hidden_size", "depth", "num_heads", "mlp_ratio",
            )) or (reference_config is not None and reference_config != source_config):
                raise ValueError("Target stDiff must share the source model configuration.")
            reference_config = source_config
            del source_checkpoint
        experiment["model"] = reference_config
        train_indices, validation_indices, test_indices = (
            indices.numpy() for indices in split_target_spots(len(prepared.spatial_array), seed=settings.split_seed)
        )
        experiment.update(
            training_domain="target",
            target_spot_split={
                "protocol": TARGET_HELD_OUT_SPOTS, "seed": settings.split_seed, "shared_across_gene_folds": True,
            },
        )
        experiment["algorithm_notes"].update(
            training_samples="target_spatial_train", target_validation="held_out_denoising_loss",
        )
    if method_key == "spadit":
        experiment["model"].update(
            input_size=prepared.spatial_array.shape[0],
            condition_size=prepared.seq_array.shape[0],
            gene_count=len(prepared.genes),
        )
        experiment["algorithm_notes"] = {
            "variant": "SpaDiT_NewCodeNewExamples",
            "upstream": "https://github.com/wenwenmin/SpaDiT/tree/7d86345357f7eb3e7820f08a0328ab67b4a05959/SpaDiT_NewCodeNewExamples",
            "sample_axis": "genes",
            "training_target": "observed_st_gene_profiles_all_spots",
            "objective": "sparse_weighted_x_pred_without_entry_mask",
            "sampler": "x_pred_euler_noise_to_data",
        }
    if existing_experiment_path.is_file() and (target_training or fold is not None):
        existing_data_info = load_json(run_dir / "data_info.json")
        if (
            any(existing.get(key) != experiment.get(key) for key in ("settings", "model", "target_spot_split"))
            or any(existing_data_info.get(key) != data_info[key] for key in ("sc_sha256", "spatial_sha256", "genes"))
            or load_json(run_dir / "gene_folds.json") != fold_records(folds)
        ):
            raise ValueError("Existing training run differs from this configuration.")
    save_json(data_info, run_dir / "data_info.json")
    save_json(fold_records(folds), run_dir / "gene_folds.json")
    save_json(experiment, run_dir / "experiment.json")

    all_history: list[dict[str, float | int | str]] = []
    failures = []
    performance_path = run_dir / ("target_validation_performance.json" if target_training else "stdiff_performance.json")
    performance = load_json(performance_path) if performance_path.exists() else {}
    for fold in selected_folds:
        # Reset model/CUDA seeds for every fold.
        set_seed(settings.model_seed, deterministic=settings.deterministic)
        fold_data = build_fold_data(prepared, fold, method=method_key)
        expression, condition = fold_data.train_expression, fold_data.train_condition
        validation_loader = None
        if method_key == "stdiff":
            from source_flow_training import _split_source_cells, _atomic_torch_save
            if target_training:
                expression, condition = fold_data.spatial_expression, fold_data.spatial_condition
                names = np.asarray(prepared.adata_spatial.obs_names)
            else:
                names = np.asarray(prepared.adata_seq.obs_names)
                train_indices, validation_indices = (
                    idx.numpy() for idx in _split_source_cells(
                        len(expression), 0.2, augment_source=settings.augment_source,
                        generator=torch.Generator().manual_seed(settings.model_seed + fold.fold),
                    )
                )
                if settings.augment_source:
                    names = np.tile(names[:len(expression) // 2], 2)
            val_x, val_c = expression[validation_indices], condition[validation_indices]
            expression, condition = expression[train_indices], condition[train_indices]
            validation_loader = get_data_loader(
                val_x, val_c, batch_size=settings.batch_size, is_shuffle=False, seed=settings.model_seed,
            )
        train_loader = get_data_loader(
            expression,
            condition,
            batch_size=settings.batch_size,
            is_shuffle=True,
            seed=settings.model_seed,
            num_workers=settings.num_workers,
        )
        model = build_model(method_key, **experiment["model"])
        history, optimizer = train_one_fold(
            model,
            train_loader,
            method=method_key,
            mask=fold_data.mask,
            learning_rate=float(settings.learning_rate),
            epochs=settings.epochs,
            diffusion_steps=settings.diffusion_steps,
            device=resolved_device,
            show_progress=settings.show_progress,
            validation_loader=validation_loader, validation_seed=settings.model_seed + 10_000 + fold.fold,
            sc_mean=fold_data.spatial_condition.mean(axis=0) if method_key == "spadit" else None,
        )
        for record in history:
            all_history.append(
                {"method": method_key, "fold": fold.fold, **record}
            )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "method": method_key,
            "fold": fold.fold,
            "test_indices": fold.test_indices,
            "test_genes": list(fold.test_genes),
            "genes": prepared.genes.tolist(),
            "mask": fold_data.mask,
            "model_config": experiment["model"],
            "training_settings": asdict(settings),
            "epoch": settings.epochs,
        }
        checkpoint_path = checkpoint_dir / f"fold_{fold.fold:02d}.pt"
        if method_key == "stdiff":
            best = next(row for row in history if row["selected_checkpoint"])
            metrics = _stdiff_performance(
                model, val_x, val_c, expression.mean(axis=0), fold, fold_data.mask,
                names[validation_indices], prepared.genes.tolist(), settings, resolved_device,
                best["validation_loss"],
            )
            performance[f"fold_{fold.fold:02d}"] = metrics
            save_json(performance, performance_path)
            if not metrics["passed"]:
                failures.append(fold.fold)
            checkpoint.update(
                preprocessing=GENE_LOCAL_PREPROCESSING, training_domain=training_domain,
                training_status="complete", train_indices=train_indices, validation_indices=validation_indices,
                checkpoint_selection=experiment["algorithm_notes"]["checkpoint_selection"],
                training_stopped_epoch=settings.epochs, epoch=best["epoch"],
                validation_loss=best["validation_loss"], validation_performance=metrics,
            )
            if target_training:
                checkpoint.update(target_spot_protocol=TARGET_HELD_OUT_SPOTS, target_transfer_spot_indices=test_indices,
                                  target_validation_loss=best["validation_loss"])
            _atomic_torch_save(checkpoint, checkpoint_path)
        else:
            torch.save(checkpoint, checkpoint_path)

    history_frame = pd.DataFrame(all_history)
    history_path = run_dir / "train_history.csv"
    if allow_existing and history_path.is_file():
        previous = pd.read_csv(history_path)
        history_frame = pd.concat(
            [previous[~previous["fold"].isin(history_frame["fold"])], history_frame], ignore_index=True,
        )
    history_frame.to_csv(history_path, index=False)
    if settings.make_plots and not history_frame.empty:
        _plot_training_history(
            history_frame,
            output_path=run_dir / "training_loss.png",
        )
    if failures and not allow_failed_performance:
        raise RuntimeError(f"stDiff validation gate failed for folds {failures}. See {performance_path}")
    return run_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", type=str.lower, choices=("stdiff", "imdt", "spadit"), required=True)
    parser.add_argument(
        "--architecture",
        choices=(GENE_ATTENTION, BATCH_ATTENTION),
        help="Default: gene_attention for stDiff, batch_attention for IMD-T and SpaDiT.",
    )
    parser.add_argument("--dataset", help="Default dataset5, or the source benchmark for target training.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--sc-path", default=None)
    parser.add_argument("--spatial-path", default=None)
    parser.add_argument(
        "--output-dir",
        help=f"Required except for SpaDiT, which defaults to {DEFAULT_SPADIT_TRAINING_DIR}/<dataset>_seed<seed>.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--batch-size", type=int, help="Default: 64 genes for SpaDiT, 8 for gene attention, 512 otherwise."
    )
    parser.add_argument(
        "--hidden-size", type=int, help="Default: 256 for SpaDiT and gene attention, 1024 otherwise."
    )
    parser.add_argument("--heads", type=int)
    parser.add_argument("--depth", type=int, help="Default: 16 for SpaDiT, 6 otherwise.")
    parser.add_argument("--steps", type=int, help="Default: 100 for SpaDiT, 1500 otherwise.")
    parser.add_argument("--epochs", type=int, help="Default: 1000 for SpaDiT, 900 otherwise.")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--augment-source",
        action="store_true",
        default=None,
        help="Duplicate source cells with a fixed expression offset.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        help="Fixed expression offset used with --augment-source (default: 10.0).",
    )
    parser.add_argument("--seed", type=int, help="Gene split seed (default: 0, or the source split seed for target training).")
    parser.add_argument("--model-seed", type=int, help="Training randomness seed.")
    parser.add_argument("--fold", type=int, help="Train only this gene fold; default: all folds.")
    parser.add_argument("--training-domain", choices=("source", "target"), default="source")
    parser.add_argument("--source-run-dir", help="Source stDiff run to match when training a supervised target model.")
    parser.add_argument("--validation-num-noise-samples", type=int)
    parser.add_argument("--validation-batch-size", type=int)
    parser.add_argument("--allow-failed-performance", action="store_true", help="Keep failed folds for diagnostic evaluation.")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    train_experiment(
        method=args.method,
        dataset=args.dataset,
        data_root=args.data_root,
        sc_path=args.sc_path,
        spatial_path=args.spatial_path,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        allow_existing=args.allow_existing,
        architecture=args.architecture,
        training_domain=args.training_domain,
        source_run_dir=args.source_run_dir,
        allow_failed_performance=args.allow_failed_performance,
        fold=args.fold,
        train_params={
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "num_heads": args.heads,
            "depth": args.depth,
            "diffusion_steps": args.steps,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "augment_source": args.augment_source,
            "noise_std": args.noise_std,
            "model_seed": args.model_seed,
            "validation_num_noise_samples": args.validation_num_noise_samples,
            "validation_batch_size": args.validation_batch_size,
            "show_progress": not args.no_progress,
            "make_plots": not args.no_plots,
        },
    )


if __name__ == "__main__":
    main()


__all__ = [
    "IMDT_DEFAULT_LR",
    "STDIFF_DEFAULT_LR",
    "TrainSettings",
    "train_experiment",
    "train_one_fold",
]
