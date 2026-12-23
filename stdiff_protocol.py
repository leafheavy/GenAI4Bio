"""Validate source and supervised ST stDiff runs for held-out path evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from Dataloader import GENE_LOCAL_PREPROCESSING, build_gene_folds, fold_records
from model import GENE_ATTENTION, checkpoint_attention_architecture
from utils import load_json


@dataclass(frozen=True)
class StDiffMetadata:
    root: Path
    experiment: dict
    data_info: dict
    folds: list[dict]
    domain: str

    def checkpoint_path(self, fold: int) -> Path:
        return self.root / "checkpoints" / f"fold_{fold:02d}.pt"


def read_stdiff_metadata(run_dir: str | Path, domain: str) -> StDiffMetadata:
    root = Path(run_dir).expanduser().resolve()
    experiment = load_json(root / "experiment.json")
    data_info = load_json(root / "data_info.json")
    folds = load_json(root / "gene_folds.json")
    if (
        experiment.get("method") != "stdiff"
        or experiment.get("training_domain", "source") != domain
        or experiment.get("preprocessing") != GENE_LOCAL_PREPROCESSING
        or experiment.get("model", {}).get("architecture", GENE_ATTENTION) != GENE_ATTENTION
    ):
        raise ValueError(f"Expected a gene-local, gene-attention {domain} stDiff run at {root}.")
    settings = experiment["settings"]
    expected = fold_records(build_gene_folds(
        data_info["genes"], n_splits=settings["n_splits"], random_state=settings["split_seed"],
    ))
    if folds != expected:
        raise ValueError(f"Stored stDiff gene folds disagree with the gene order or split seed: {root}.")
    return StDiffMetadata(root, experiment, data_info, folds, domain)


def validate_stdiff_checkpoint(metadata: StDiffMetadata, checkpoint: dict, fold: int) -> dict:
    """Return the checked model configuration, including legacy source architecture tags."""
    experiment, data_info = metadata.experiment, metadata.data_info
    if not 1 <= fold <= len(metadata.folds):
        raise ValueError(f"Unknown stDiff fold {fold} in {metadata.root}.")
    record = metadata.folds[fold - 1]
    settings, saved = experiment["settings"], checkpoint.get("training_settings", {})
    genes = data_info["genes"]
    mask = np.ones(len(genes), dtype=bool)
    mask[record["test_indices"]] = False
    if (
        checkpoint.get("method") != "stdiff"
        or checkpoint.get("training_domain", "source") != metadata.domain
        or checkpoint.get("training_status", "complete") != "complete"
        or checkpoint.get("preprocessing", experiment["preprocessing"]) != experiment["preprocessing"]
        or checkpoint.get("fold") != fold
        or checkpoint.get("genes") != genes
        or not np.array_equal(checkpoint.get("mask"), mask)
        or not np.array_equal(checkpoint.get("test_indices"), record["test_indices"])
        or list(checkpoint.get("test_genes", ())) != record["test_genes"]
        or checkpoint.get("epoch") != settings["epochs"]
        or any(saved.get(key) != settings[key]
               for key in ("n_splits", "split_seed", "model_seed", "diffusion_steps", "epochs"))
        or saved.get("augment_source", True) != settings.get("augment_source", True)
    ):
        raise ValueError(f"Incompatible or unfinished {metadata.domain} stDiff checkpoint: {metadata.checkpoint_path(fold)}.")
    if metadata.domain == "target" and (
        saved.get("augment_source", True)
        or checkpoint.get("checkpoint_selection") != "last_epoch"
        or not np.isfinite(float(checkpoint.get("target_validation_loss", np.nan)))
    ):
        raise ValueError("Target stDiff requires an unaugmented, completed ST-trained checkpoint with finite validation loss.")
    architecture = checkpoint_attention_architecture("stdiff", experiment["model"], checkpoint)
    config = dict(experiment["model"], architecture=architecture)
    if (
        architecture != GENE_ATTENTION
        or dict(checkpoint.get("model_config", {}), architecture=architecture) != config
        or config["input_size"] != len(genes)
    ):
        raise ValueError("Experiment B requires the same row-separable gene-attention stDiff configuration.")
    return config


def validate_stdiff_reference(
    source: StDiffMetadata, target: StDiffMetadata, source_config: dict, target_config: dict,
) -> None:
    if (
        any(source.data_info[key] != target.data_info[key] for key in ("sc_sha256", "spatial_sha256", "genes"))
        or source.folds != target.folds
        or source_config != target_config
        or source.experiment["settings"]["diffusion_steps"] != target.experiment["settings"]["diffusion_steps"]
    ):
        raise ValueError("Source and target stDiff runs must share their data, gene folds, architecture and diffusion schedule.")


def load_stdiff_checkpoint(metadata: StDiffMetadata, fold: int) -> tuple[dict, dict]:
    checkpoint = torch.load(metadata.checkpoint_path(fold), map_location="cpu", weights_only=False)
    return checkpoint, validate_stdiff_checkpoint(metadata, checkpoint, fold)
