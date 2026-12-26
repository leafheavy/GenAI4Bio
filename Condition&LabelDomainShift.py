"""Condition&LabelDomainShift: six shifts of a disjoint, SC-derived pseudo-target.

First split the original SC rows. Train the usual source and held-out target
models on source.h5ad and target.h5ad *before* applying any shift. Evaluation
transports the independent reference path statically, then reuses Experiment B.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import experiment_b as paired
from prepare_observed_calibration import prepare
from source_flow import MISSING_ONLY_FLOW, source_flow_mode
from utils import ensure_output_dir, load_json, save_json, sha256_file


CASES = {
    "A": (0.0, 0.0), "B": (0.2, 0.2), "C": (0.2, 0.1),
    "D": (0.2, 0.0), "E": (0.2, -0.2), "F": (0.0, 0.2),
}
SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def split_sc(args):
    from Dataloader import read_h5ad

    sc = read_h5ad(args.sc_path)
    if not sc.obs_names.is_unique:
        raise ValueError("SC cell identifiers must be unique before splitting.")
    n = round(args.target_fraction * sc.n_obs)
    if min(n, sc.n_obs - n) < 5:
        raise ValueError("At least five cells per domain are required.")
    target, source = np.split(np.random.default_rng(args.seed).permutation(sc.n_obs), [n])
    root = ensure_output_dir(args.output_dir)
    manifest = {"sc_sha256": sha256_file(args.sc_path), "seed": args.seed}
    for domain, rows in (("source", source), ("target", target)):
        path = root / f"{domain}.h5ad"
        sc[np.sort(rows)].copy().write_h5ad(path)
        manifest[domain] = {"cells": len(rows), "sha256": sha256_file(path)}
    save_json(manifest, root / "split.json")
    print(root / "split.json")


@dataclass(frozen=True)
class ReferenceShift:
    """Known static transport of the unshifted target reference, never fitted."""

    case: str
    a: float
    b: float
    offsets: torch.Tensor

    @property
    def description(self):
        return {"case": self.case, "a": self.a, "b": self.b, "reference": "static_target_transport"}

    def inverse_condition(self, observed):
        return observed - self.a

    def forward_missing(self, missing):
        return missing + self.b

    def push_forward(self, state, velocity):
        return state + self.offsets, velocity


def shift_target(source, case):
    a, b = CASES[case]
    x = source.target_expression
    offsets = torch.where(source.observed_mask.to(x.device), a, b).to(x.dtype)
    return replace(source, target_expression=x + offsets), ReferenceShift(case, a, b, offsets)


def evaluate_grid(args):
    split = Path(args.split_dir)
    manifest = load_json(split / "split.json")
    args.sc_path, args.spatial_path = split / "source.h5ad", split / "target.h5ad"
    for name, path in (("source", args.sc_path), ("target", args.spatial_path)):
        if sha256_file(path) != manifest[name]["sha256"]:
            raise ValueError(f"{name} data differ from the controlled SC split.")
    root = ensure_output_dir(args.output_dir)
    save_json(manifest, root / "split.json")
    rows = []
    for fold in args.folds:
        run = argparse.Namespace(**vars(args))
        run.fold = fold
        source, references, runs, partitions = paired.load_evaluation(run)
        if source.checkpoint["method"] == "source_flow" and (
            source_flow_mode(source.checkpoint["model_config"]) != MISSING_ONLY_FLOW
        ):
            raise ValueError("Use missing-only Flow for the controlled comparison.")
        # Only two observed worlds. Hold the fit, validation choice and kernel
        # fixed across label shifts and strengths within each world.
        fits = {}
        for case in args.cases:
            shifted, reference = shift_target(source, case)
            a = reference.a
            if a not in fits:
                fit = argparse.Namespace(**vars(run))
                fit.target_run_dir = run.target_run_dir[0]
                fit.output_dir = root / "fits" / f"fold{fold}" / f"a{a}"
                fit.seed = args.fit_seed
                fits[a] = prepare(fit, condition_shift=a)
            run.calibration_dir, run.condition_shift = fits[a], a
            for alpha in args.alpha:
                run.translation_alpha = alpha
                out = root / case / f"alpha{alpha}" / f"fold{fold}"
                run.output_dir = out
                paired.evaluate(run, loaded=(shifted, references, runs, partitions), reference_adapter=reference)
                result = load_json(out / "summary.json")
                diag = load_json(out / "translation_diagnostics.json")
                mmd = diag["observed_test_mmd_squared"]
                delta = result["calibration"]["selected_delta"]
                rows.append({
                    **reference.description, "fold": fold, "alpha": alpha,
                    "selected_delta": delta, "applied_delta": alpha * delta,
                    "MMD2_base": mmd["base"], "MMD2_calibrated": mmd["calibrated"],
                    **{k: v["mean"] for k, v in result["path_across_target_seeds"].items()},
                    **{f"delta_{k}": v["delta"] for k, v in result["paired_completion"].items()},
                    **{f"preclip_MSE_{k}": v for k, v in diag["preclip_model_mse"].items()},
                })
        del source, shifted, references
    table = pd.DataFrame(rows)
    table.to_csv(root / "by_fold.csv", index=False)
    if len(args.folds) == 5:
        for case in args.cases:
            for alpha in args.alpha:
                group = root / case / f"alpha{alpha}"
                paired.summarize([group / f"fold{i}" for i in args.folds], group / "summary")
        # Equal weights. Do not silently average a metric over fewer than five folds.
        means = table.drop(columns="fold").groupby(["case", "a", "b", "reference", "alpha"], sort=False)
        means.agg(lambda s: s.mean(skipna=False)).to_csv(root / "five_fold.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Create disjoint raw SC subsets before training.")
    split.add_argument("--sc-path", required=True)
    split.add_argument("--output-dir", required=True)
    split.add_argument("--target-fraction", type=float, default=0.5)
    split.add_argument("--seed", type=int, default=0)
    run = commands.add_parser("evaluate", help="Use checkpoints trained on the unshifted split.")
    paired.add_sampling_arguments(run)
    run.set_defaults(check_only=False, calibration_method="translation", translation_diagnostics=True)
    run.add_argument("--split-dir", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--folds", "--fold", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    run.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    run.add_argument("--fit-seed", type=int, default=1212)
    run.add_argument("--max-fit-rows", type=int, default=0)
    strength = run.add_mutually_exclusive_group()
    strength.add_argument("--alpha", "--translation-alpha", type=float, nargs="+", default=[1.0])
    strength.add_argument("--sweep", action="store_true", help=f"Evaluate alpha = {SWEEP}.")
    args = parser.parse_args(argv)
    if args.command == "split":
        if not 0 < args.target_fraction < 1 or args.seed < 0:
            split.error("Choose 0 < target fraction < 1 and a nonnegative seed.")
        return split_sc(args)
    args.fold = args.folds[0]
    paired.validate_sampling_arguments(run, args)
    if args.sweep:
        args.alpha = SWEEP
    if any(len(set(seq)) != len(seq) for seq in (args.folds, args.cases, args.alpha)):
        run.error("Folds, cases and strengths must each be unique.")
    if any(not np.isfinite(x) or x < 0 for x in args.alpha):
        run.error("Alpha must be finite and nonnegative.")
    if args.fit_seed < 0 or args.max_fit_rows < 0 or args.max_fit_rows == 1:
        run.error("Use a nonnegative fit seed and either zero or at least two fitting rows.")
    evaluate_grid(args)


if __name__ == "__main__":
    main()
