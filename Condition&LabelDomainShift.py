"""Condition&LabelDomainShift: six shifts of a disjoint, SC-derived pseudo-target.

First split the original SC rows. Train the usual source and held-out target
models on source.h5ad and target.h5ad *before* applying any shift. Evaluation
transports the independent reference path statically, then reuses Experiment B.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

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


class _FoldSamples:
    """One fold, fixed noise stream. Cache draws only, never labels, losses or scores."""

    def __init__(self, directory, observed):
        self.directory = Path(directory)
        self.observed = observed

    def for_shift(self, shift):
        # Keep the observed inverse transform identical, including float32 rounding.
        neutral = replace(shift, b=0.0, offsets=shift.offsets.masked_fill(~self.observed, 0))

        def sample(spot, model, calibration, generate):
            target = calibration is shift
            transform = neutral if target else calibration
            key = "target" if target else "base" if transform is None else transform.effective_delta
            file = self.directory / f"{shift.a}_{spot}_{id(model)}_{key}.npz"
            if file.exists():
                with np.load(file, allow_pickle=False) as data:
                    states, draws = data["states"], data["draws"]
                    velocity = data["velocity"] if "velocity" in data else None
            else:
                path, draws = generate(model, transform)
                states, velocity = path if isinstance(path, tuple) else (path, None)
                extra = {} if velocity is None else {"velocity": velocity}
                np.savez(file, states=states, draws=draws, **extra)

            if target and shift.b:
                # Flow shifts float32 samples before promoting states to float64.
                states = shift.forward_missing(states.astype(draws.dtype, copy=False)).astype(states.dtype, copy=False)
                draws = shift.forward_missing(draws)
            return (states if velocity is None else (states, velocity)), draws

        return sample


def evaluate_grid(args):
    split = Path(args.split_dir)
    manifest = load_json(split / "split.json")
    args.sc_path, args.spatial_path = split / "source.h5ad", split / "target.h5ad"
    for name, path in (("source", args.sc_path), ("target", args.spatial_path)):
        if sha256_file(path) != manifest[name]["sha256"]:
            raise ValueError(f"{name} data differ from the controlled SC split.")
    root = Path(args.output_dir).expanduser().resolve()
    plan = dict(split=manifest, folds=list(args.folds), cases=list(args.cases), alpha=list(args.alpha),
                fit_seed=args.fit_seed, max_fit_rows=args.max_fit_rows)
    if (root / "grid.json").exists():
        if load_json(root / "grid.json") != plan:
            raise ValueError("Controlled split or grid changed. Use a new output directory.")
    else:
        ensure_output_dir(root)
        save_json(manifest, root / "split.json")
        save_json(plan, root / "grid.json")
    rows = []
    for fold in args.folds:
        run = argparse.Namespace(**vars(args))
        run.fold = fold
        with TemporaryDirectory(dir=root, prefix=f".draws-fold{fold}-") as directory:
            rows.extend(_evaluate_fold(run, root, directory))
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


def _evaluate_fold(run, root, directory):
    fold = run.fold
    source, references, runs, partitions = paired.load_evaluation(run)
    if source.checkpoint["method"] == "source_flow" and (
        source_flow_mode(source.checkpoint["model_config"]) != MISSING_ONLY_FLOW
    ):
        raise ValueError("Use missing-only Flow for the controlled comparison.")
    cache = _FoldSamples(directory, source.observed_mask.to(source.target_expression.device))
    for case in run.cases:
        shifted, reference = shift_target(source, case)
        sample_cache = None if run.no_reuse else cache.for_shift(reference)
        a = reference.a
        run.calibration_dir = root / "fits" / f"fold{fold}" / f"a{a}"
        run.condition_shift = a
        if not (run.calibration_dir / "calibration.json").is_file():
            fit = argparse.Namespace(**vars(run))
            fit.target_run_dir = run.target_run_dir[0]
            fit.output_dir = run.calibration_dir
            fit.seed = run.fit_seed
            prepare(fit, condition_shift=a)
        for alpha in run.alpha:
            run.translation_alpha = alpha
            out = root / case / f"alpha{alpha}" / f"fold{fold}"
            run.output_dir = out
            run.resume_spots = root / "resume" / case / f"alpha{alpha}" / f"fold{fold}"
            paired.evaluate(run, loaded=(shifted, references, runs, partitions),
                            reference_adapter=reference, sample_cache=sample_cache)
            yield _fold_row(out, reference, fold, alpha)


def _fold_row(out, reference, fold, alpha):
    result = load_json(out / "summary.json")
    diag = load_json(out / "translation_diagnostics.json")
    mmd = diag["observed_test_mmd_squared"]
    delta = result["calibration"]["selected_delta"]
    return {
        **reference.description, "fold": fold, "alpha": alpha,
        "selected_delta": delta, "applied_delta": alpha * delta,
        "MMD2_base": mmd["base"], "MMD2_calibrated": mmd["calibrated"],
        **{k: v["mean"] for k, v in result["path_across_target_seeds"].items()},
        **{f"delta_{k}": v["delta"] for k, v in result["paired_completion"].items()},
        **{f"preclip_MSE_{k}": v for k, v in diag["preclip_model_mse"].items()},
    }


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
    run.add_argument("--no-reuse", action="store_true", help="Regenerate all paths to check numerical equivalence.")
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
