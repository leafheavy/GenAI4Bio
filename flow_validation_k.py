"""Nested K sweep on frozen missing-only Flow validation rows. Never reads test scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from random_re_masking import build_masked_condition
from source_flow import MISSING_ONLY_FLOW, load_source_flow_checkpoint, score_validation_draws
from utils import load_json, sha256_file


COUNTS = (1, 4, 16, 32, 64)


@torch.inference_mode()
def sweep(run, fold, device, batch_size, counts=COUNTS):
    experiment = load_json(run / "experiment.json")
    domain = experiment.get("training_domain", "source")
    key = "source_performance" if domain == "source" else "target_validation_performance"
    folder = run / key / f"fold_{fold:02d}"
    record = load_json(folder / "flow_performance.json")
    steps = record["ode_steps"]
    weights = run / "checkpoints" / f"fold_{fold:02d}.pt"
    sampler, _, ckpt = load_source_flow_checkpoint(
        str(weights), device=device, num_steps=steps, training_domain=domain,
        require_row_separable=True, require_validated_performance=False,
    )
    if (sampler.flow_mode != MISSING_ONLY_FLOW or record["ode_method"] != "rk4"
            or ckpt[key] != record or ckpt["fold"] != fold or record["num_noise_samples"] != 4):
        raise ValueError(f"Inconsistent or unsupported validation record in {run}")
    data = torch.load(folder / "flow_performance_tensors.pt", map_location="cpu", weights_only=True)
    truth = data["ground_truth"]
    indices = data["target_gene_indices"]
    if len(truth) != len(ckpt["validation_indices"]) or not np.array_equal(indices, ckpt["test_indices"]):
        raise ValueError("Validation split or missing gene indices differ.")
    condition = build_masked_condition(truth, torch.as_tensor(ckpt["mask"], dtype=torch.bool))
    seed = ckpt["training_settings"]["model_seed"]
    rng = torch.Generator().manual_seed(seed + 20_000 + fold)
    digest = sha256_file(weights)
    limits = record["quality_thresholds"]
    total = torch.zeros_like(truth)
    previous = 0
    for k in counts:
        # Preserve the original CPU RNG calls, even when coalescing independent GPU rows.
        noise = torch.cat([
            torch.randn(chunk.shape, generator=rng, dtype=truth.dtype)
            for _ in range(k - previous) for chunk in truth.split(record["batch_size"])
        ])
        predicted = torch.empty_like(noise)
        for start in range(0, len(noise), batch_size):
            block = noise[start:start + batch_size]
            rows = torch.arange(start, start + len(block)) % len(truth)
            predicted[start:start + len(block)] = sampler(block.to(device), condition[rows].to(device)).cpu()
        if not torch.isfinite(predicted).all():
            raise FloatingPointError("Nonfinite validation predictions.")
        for draw in predicted.split(len(truth)):
            total += draw
        previous = k
        metrics = score_validation_draws(
            total / k, truth, indices, data["baseline_mean"], ckpt["genes"], range(len(truth)),
            validation_loss=record["validation_cfm_loss"], num_noise_samples=k, batch_size=batch_size,
            max_relative_mse=limits["max_relative_mse"], min_median_spcc=limits["min_median_SPCC"],
        )
        if k == 4 and (metrics["passed"] != record["passed"] or not np.allclose(
            [metrics["relative_mse"], metrics["median_SPCC"]],
            [record["relative_mse"], record["median_SPCC"]], atol=1e-4, rtol=1e-5,
        )):
            raise ValueError("K=4 replay differs. Retry with the original validation batch size.")
        yield dict(dataset=experiment["dataset"], fold=fold, domain=domain, seed=seed, K=k,
                   rows=len(truth), ode_steps=steps, checkpoint_sha256=digest,
                   relative_mse=metrics["relative_mse"], median_SPCC=metrics["median_SPCC"],
                   passed=metrics["passed"], original_K4_passed=record["passed"],
                   original_K4_relative_mse=record["relative_mse"], original_K4_SPCC=record["median_SPCC"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Use a new output CSV and a positive batch size.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in sweep(args.run_dir, args.fold, torch.device(args.device), args.batch_size):
        rows.append(row)
        pending = args.output.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(pending, index=False)
        pending.replace(args.output)
        print(row, flush=True)


if __name__ == "__main__":
    main()
