"""Train row-separable gene-attention conditional flow-matching models."""

from __future__ import annotations

import argparse
import errno
import os
import random
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.elastic.multiprocessing.errors import record as record_distributed_errors
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from tqdm import tqdm

try:
    from .source_flow import (
        FULL_GENE_FLOW,
        GENE_ATTENTION_ARCHITECTURE,
        MISSING_ONLY_FLOW,
        TARGET_ALL_SPOTS,
        TARGET_HELD_OUT_SPOTS,
        build_source_flow_model,
        conditional_flow_matching_loss,
        evaluate_flow_imputation,
        evaluate_flow_matching_loss,
        freeze_source_flow_model,
        source_flow_mode,
        source_flow_model_config_from_checkpoint,
        target_spot_partitions,
    )
except ImportError:
    from source_flow import (
        FULL_GENE_FLOW,
        GENE_ATTENTION_ARCHITECTURE,
        MISSING_ONLY_FLOW,
        TARGET_ALL_SPOTS,
        TARGET_HELD_OUT_SPOTS,
        build_source_flow_model,
        conditional_flow_matching_loss,
        evaluate_flow_imputation,
        evaluate_flow_matching_loss,
        freeze_source_flow_model,
        source_flow_mode,
        source_flow_model_config_from_checkpoint,
        target_spot_partitions,
    )


def resolve_amp_dtype(
    device: torch.device,
    amp_mode: str = "auto",
) -> torch.dtype | None:
    if amp_mode == "off":
        return None

    if device.type != "cuda":
        return None

    if amp_mode == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if amp_mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前 CUDA 设备不支持 BF16。")
        return torch.bfloat16

    if amp_mode == "fp16":
        return torch.float16

    raise ValueError(f"Unsupported AMP mode: {amp_mode}")


def _configure_compiled_backward_autocast(
    *,
    compile_model: bool,
    amp_dtype: torch.dtype | None,
) -> str:
    """Make the compiled backward match this loop's autocast placement.

    The forward is evaluated inside autocast and ``backward()`` is intentionally
    called outside it, following PyTorch AMP guidance.  Compiled autograd must
    therefore be told not to apply autocast to the backward pass.  PyTorch warns
    that leaving its default forward-context assumption in this pattern can
    silently produce incorrect gradients.
    """

    if not compile_model or amp_dtype is None:
        return "not_applicable"
    try:
        from torch._functorch import config as functorch_config
    except ImportError as error:
        raise RuntimeError(
            "torch.compile together with AMP requires a PyTorch version that "
            "provides torch._functorch.config.backward_pass_autocast. Upgrade "
            "PyTorch or omit --torch-compile."
        ) from error
    if not hasattr(functorch_config, "backward_pass_autocast"):
        raise RuntimeError(
            "This PyTorch version cannot configure compiled-backward autocast. "
            "Upgrade PyTorch or omit --torch-compile when AMP is enabled."
        )
    functorch_config.backward_pass_autocast = "off"
    return "off"


def _atomic_torch_save(payload: object, destination: str | Path) -> Path:
    """Write a checkpoint without exposing a partially written final file."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


_RUN_LOCK_NAME = ".source_flow.lock"
_RESUME_SPLIT_FIELDS = (
    "train_indices", "validation_indices", "target_transfer_spot_indices", "test_indices"
)


def _latest_checkpoint_path(run_dir: Path, fold: int) -> Path:
    return run_dir / "training_checkpoints" / f"fold_{fold:02d}_latest.pt"


def _remove_latest_checkpoint(path: Path) -> None:
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


@contextmanager
def _lock_run_directory(output_dir: str, *, create: bool = False):
    """Allow only one Linux training or evaluation launcher to write a run."""
    directory = Path(output_dir).expanduser().resolve()
    if os.name != "posix" or (not create and not directory.is_dir()):
        yield
        return
    import fcntl

    if create:
        directory.mkdir(parents=True, exist_ok=True)
    # Keep the inode so concurrent launchers always lock the same file.
    with (directory / _RUN_LOCK_NAME).open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing this run: {directory}") from error
        yield


@dataclass(frozen=True)
class _FoldCheckpoints:
    latest: Path
    best: Path
    metadata: Mapping[str, Any]
    resume: bool
    every: int = 1

    def save_best(
        self, weights: Mapping[str, torch.Tensor], epoch: int, validation_loss: float
    ) -> None:
        _atomic_torch_save(
            {
                **self.metadata,
                "model_state_dict": weights,
                "epoch": epoch,
                "validation_cfm_loss": validation_loss,
                "training_status": "training_in_progress",
            },
            self.best,
        )

    def load_latest(self) -> Optional[dict[str, Any]]:
        if not self.resume or not self.latest.is_file():
            return None
        state = torch.load(self.latest, map_location="cpu", weights_only=False)
        if state.get("version") != 1 or state.get("fold") != self.metadata["fold"]:
            raise ValueError(f"Invalid source-flow training checkpoint: {self.latest}")
        if state.get("augment_source", True) != self.metadata["augment_source"]:
            raise ValueError(f"Checkpoint source augmentation differs: {self.latest}")
        if state.get("training_domain", "source") != self.metadata["training_domain"]:
            raise ValueError(f"Checkpoint training domain differs: {self.latest}")
        if state.get("flow_mode", FULL_GENE_FLOW) != source_flow_mode(
            self.metadata["model_config"]
        ):
            raise ValueError(f"Checkpoint flow mode differs: {self.latest}")
        for field in _RESUME_SPLIT_FIELDS:
            value = self.metadata[field]
            if not np.array_equal(state["split"][field], value):
                raise ValueError(f"Checkpoint split differs for {field}: {self.latest}")
        return state


def _epoch_rng_state(
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    validation_loader: Optional[torch.utils.data.DataLoader],
) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "train_loader": (
            train_loader.generator.get_state() if train_loader.generator is not None else None
        ),
        "validation_loader": (
            validation_loader.generator.get_state()
            if validation_loader is not None and validation_loader.generator is not None
            else None
        ),
    }


def _restore_epoch_rng_state(
    state: Mapping[str, Any],
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    validation_loader: Optional[torch.utils.data.DataLoader],
) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    if train_loader.generator is not None:
        train_loader.generator.set_state(state["train_loader"])
    if validation_loader is not None and validation_loader.generator is not None:
        validation_loader.generator.set_state(state["validation_loader"])


@dataclass(frozen=True)
class SourceFlowTrainSettings:
    batch_size: int = 512
    hidden_size: int = 1024
    depth: int = 6
    num_heads: int = 16
    mlp_ratio: float = 4.0
    epochs: int = 900
    learning_rate: float = 1e-4
    noise_std: float = 10.0
    n_splits: int = 5
    split_seed: int = 0
    model_seed: int = 1202
    time_embedding_scale: float = 1000.0
    num_workers: int = 0
    validation_fraction: float = 0.2
    validation_batch_size: int = 32
    validation_max_samples: int = 512
    validation_num_noise_samples: int = 16
    validation_ode_steps: int = 150
    max_validation_relative_mse: float = 1.0
    min_validation_spcc: float = 0.0
    fail_on_performance: bool = True
    show_progress: bool = True
    deterministic: bool = False
    amp_mode: str = "auto"
    compile_model: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    augment_source: bool = False
    training_domain: str = "source"
    flow_mode: str = MISSING_ONLY_FLOW

    def validate(self) -> None:
        if self.flow_mode not in (MISSING_ONLY_FLOW, FULL_GENE_FLOW):
            raise ValueError(f"Unsupported flow mode: {self.flow_mode!r}.")
        if self.training_domain not in ("source", "target"):
            raise ValueError("training_domain must be 'source' or 'target'.")
        if self.training_domain == "target" and self.augment_source:
            raise ValueError("--augment-source is only supported for source training.")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be positive.")
        if self.hidden_size < 1 or self.depth < 1 or self.num_heads < 1:
            raise ValueError("Model dimensions must be positive.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        if self.learning_rate <= 0 or self.time_embedding_scale <= 0:
            raise ValueError("learning_rate and time_embedding_scale must be positive.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between 0 and 1.")
        if (
            min(
                self.validation_batch_size,
                self.validation_max_samples,
                self.validation_num_noise_samples,
                self.validation_ode_steps,
            )
            < 1
        ):
            raise ValueError(
                "Validation sizes, samples, and ODE steps must be positive."
            )
        if self.max_validation_relative_mse <= 0:
            raise ValueError("max_validation_relative_mse must be positive.")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience cannot be negative.")
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta cannot be negative.")


def train_one_source_flow_fold(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    *,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    show_progress: bool,
    validation_dataloader: Optional[torch.utils.data.DataLoader] = None,
    validation_seed: int = 0,
    amp_mode: str = "auto",
    compile_model: bool = False,
    early_stopping_patience: int = 0,
    early_stopping_min_delta: float = 0.0,
    history_callback: Optional[Callable[[Sequence[Mapping[str, float]]], None]] = None,
    checkpoints: Optional[_FoldCheckpoints] = None,
) -> tuple[list[dict[str, float]], torch.optim.Optimizer]:
    """Train straight-path conditional flow matching on the provided split."""

    model.to(device)
    model.train()
    distributed = isinstance(dataloader.sampler, DistributedSampler)
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    primary = rank == 0
    select_best = validation_dataloader is not None and bool(
        early_stopping_patience or checkpoints is not None
    )

    if early_stopping_patience < 0:
        raise ValueError("early_stopping_patience cannot be negative.")
    if early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta cannot be negative.")
    if early_stopping_patience and validation_dataloader is None:
        raise ValueError("Early stopping requires a validation DataLoader.")

    amp_dtype = resolve_amp_dtype(device, amp_mode)
    use_amp = amp_dtype is not None
    use_fp16_scaler = amp_dtype == torch.float16
    _configure_compiled_backward_autocast(
        compile_model=compile_model,
        amp_dtype=amp_dtype,
    )

    train_model = model
    if compile_model:
        if distributed:
            raise ValueError("Omit --torch-compile for distributed source-flow training.")
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile requires PyTorch 2.x.")
        train_model = torch.compile(
            model,
            mode="default",
            fullgraph=False,
            dynamic=None,
        )
    if distributed:
        train_model = DistributedDataParallel(
            train_model,
            device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )

    optimizer = torch.optim.AdamW(model.parameters(), learning_rate, weight_decay=0.0)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_fp16_scaler,
    )

    history: list[dict[str, float]] = []
    best_validation_loss = float("inf")
    patience_validation_loss = float("inf")
    best_model_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    if checkpoints is not None:
        resume_state = checkpoints.load_latest()
        if resume_state is not None:
            history = resume_state["history"]
            if (
                len(resume_state["rank_rng"]) != world_size
                or resume_state["device_type"] != device.type
                or not 0 < resume_state["epoch"] == len(history) <= epochs
            ):
                raise ValueError(f"Incompatible training state: {checkpoints.latest}")
            model.load_state_dict(resume_state["model_state_dict"])
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            scaler.load_state_dict(resume_state["scaler_state_dict"])
            best_validation_loss = resume_state["best_validation_loss"]
            patience_validation_loss = resume_state["patience_validation_loss"]
            best_model_state = resume_state["best_model_state_dict"]
            best_epoch = resume_state["best_epoch"]
            epochs_without_improvement = resume_state["epochs_without_improvement"]
            if primary:
                # The latest snapshot is authoritative if shutdown occurred
                # just before updating the public best checkpoint or JSON.
                if select_best:
                    checkpoints.save_best(best_model_state, best_epoch, best_validation_loss)
                print(f"Resumed {checkpoints.latest.name} after epoch {len(history)}.")
            if history_callback is not None:
                history_callback(history)
            _restore_epoch_rng_state(
                resume_state["rank_rng"][rank], device, dataloader, validation_dataloader
            )
            del resume_state
    if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
        epochs = len(history)
    last_checkpoint_epoch = len(history)
    iterator = (
        tqdm(range(len(history), epochs), ncols=100, desc="train source flow")
        if show_progress
        else range(len(history), epochs)
    )
    for epoch in iterator:
        if distributed:
            dataloader.sampler.set_epoch(epoch)
        total_loss = 0.0
        batch_count = 0
        for batch_index, (target, condition) in enumerate(dataloader, start=1):
            target = target.float().to(device)
            condition = condition.float().to(device)
            optimizer.zero_grad(set_to_none=True)

            # Use automatic mixed precision if enabled
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                loss, intermediates = conditional_flow_matching_loss(
                    train_model,
                    target,
                    condition,
                )
            del intermediates

            finite = torch.isfinite(loss.detach()).to(dtype=torch.int32)
            if distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(
                    "Non-finite source-flow loss detected at "
                    f"epoch {epoch + 1}, batch {batch_index}. Training stopped "
                    "before the optimizer could corrupt the checkpoint."
                )

            scaler.scale(loss).backward()

            # 梯度裁剪必须在 unscale 之后
            scaler.unscale_(optimizer)
            try:
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                    error_if_nonfinite=True,
                )
            except RuntimeError as error:
                raise FloatingPointError(
                    "Non-finite source-flow gradient detected at "
                    f"epoch {epoch + 1}, batch {batch_index}."
                ) from error

            scaler.step(optimizer)
            scaler.update()

            # # Traditional optimizer updating
            # optimizer.zero_grad(set_to_none=True)
            # loss, _ = conditional_flow_matching_loss(model, target, condition)
            # loss.backward()
            # nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # optimizer.step()

            total_loss += float(loss.detach().item())
            batch_count += 1
        if batch_count == 0:
            raise RuntimeError("The source-flow DataLoader produced no batches.")
        nonfinite_parameters = [
            name
            for name, parameter in model.named_parameters()
            if not bool(torch.isfinite(parameter).all().item())
        ]
        if nonfinite_parameters:
            preview = ", ".join(nonfinite_parameters[:3])
            raise FloatingPointError(
                "Non-finite source-flow parameters detected after "
                f"epoch {epoch + 1}: {preview}."
            )
        mean_loss = total_loss / batch_count
        if distributed:
            reduced_loss = torch.tensor(mean_loss, device=device, dtype=torch.float64)
            dist.all_reduce(reduced_loss)
            mean_loss = reduced_loss.item() / dist.get_world_size()
        completed_epoch = epoch + 1
        record = {"epoch": float(completed_epoch), "flow_matching_loss": mean_loss}
        if validation_dataloader is not None:
            validation_loss = 0.0
            if primary:
                validation_loss = evaluate_flow_matching_loss(
                    model,
                    validation_dataloader,
                    device=device,
                    seed=validation_seed,
                )
            if distributed:
                shared_loss = torch.tensor(
                    validation_loss, device=device, dtype=torch.float64
                )
                dist.broadcast(shared_loss, src=0)
                validation_loss = shared_loss.item()
            if not np.isfinite(validation_loss):
                raise FloatingPointError(
                    "Non-finite source-flow validation loss detected after "
                    f"epoch {epoch + 1}."
                )
            record["validation_flow_matching_loss"] = validation_loss

            if select_best and validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_model_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                best_epoch = completed_epoch
            if early_stopping_patience:
                if validation_loss < patience_validation_loss - early_stopping_min_delta:
                    patience_validation_loss = validation_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
        history.append(record)
        stop_early = (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        )
        if checkpoints is not None and (
            completed_epoch % checkpoints.every == 0
            or completed_epoch == epochs
            or stop_early
        ):
            local_rng = _epoch_rng_state(device, dataloader, validation_dataloader)
            rank_rng = [None] * world_size if primary else None
            if distributed:
                dist.gather_object(local_rng, rank_rng, dst=0)
            else:
                rank_rng = [local_rng]
            if primary:
                _atomic_torch_save(
                    {
                        "version": 1,
                        "fold": checkpoints.metadata["fold"],
                        "augment_source": checkpoints.metadata["augment_source"],
                        "training_domain": checkpoints.metadata["training_domain"],
                        "flow_mode": source_flow_mode(checkpoints.metadata["model_config"]),
                        "split": {
                            field: checkpoints.metadata[field]
                            for field in _RESUME_SPLIT_FIELDS
                        },
                        "epoch": completed_epoch,
                        "device_type": device.type,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "history": history,
                        "best_model_state_dict": best_model_state,
                        "best_validation_loss": best_validation_loss,
                        "best_epoch": best_epoch,
                        "patience_validation_loss": patience_validation_loss,
                        "epochs_without_improvement": epochs_without_improvement,
                        "rank_rng": rank_rng,
                    },
                    checkpoints.latest,
                )
                # The best epoch can fall between two checkpoint writes.
                if best_epoch > last_checkpoint_epoch:
                    checkpoints.save_best(best_model_state, best_epoch, best_validation_loss)
            last_checkpoint_epoch = completed_epoch
        if history_callback is not None:
            history_callback(history)
        if show_progress:
            validation_text = (
                ""
                if validation_dataloader is None
                else f", val:{record['validation_flow_matching_loss']:.6f}"
            )
            iterator.set_postfix_str(f"cfm loss:{mean_loss:.6f}{validation_text}")
        if stop_early:
            break

    if select_best:
        if best_model_state is None:
            raise RuntimeError("Training did not observe a valid validation checkpoint.")
        model.load_state_dict(best_model_state, strict=True)
        if best_epoch != len(history):
            # Adam moments belong to the last optimized epoch, not the restored
            # best epoch.  Clearing them is safer than serializing a mismatched
            # optimizer state.
            optimizer.state.clear()
    else:
        best_epoch = len(history)
    for record in history:
        record["selected_checkpoint"] = float(int(record["epoch"]) == best_epoch)
    if history_callback is not None:
        history_callback(history)
    return history, optimizer


def _split_source_cells(
    num_cells: int,
    validation_fraction: float,
    *,
    generator: torch.Generator,
    augment_source: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split source cells, keeping each augmentation copy with its original."""

    if augment_source and num_cells % 2:
        raise ValueError("Augmented source data must contain paired cells.")
    original_count = num_cells // 2 if augment_source else num_cells
    if original_count < 2:
        raise ValueError("Training and validation require at least two source cells.")
    validation_count = min(
        original_count - 1,
        max(1, int(round(original_count * validation_fraction))),
    )
    order = torch.randperm(original_count, generator=generator)
    validation_base = order[:validation_count]
    training_base = order[validation_count:]
    if not augment_source:
        return training_base, validation_base
    return (
        torch.cat((training_base, training_base + original_count)),
        torch.cat((validation_base, validation_base + original_count)),
    )


def split_target_spots(
    num_spots: int, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return disjoint ST train, validation and test rows in a 60/20/20 split."""
    if num_spots < 3:
        raise ValueError("Target training requires at least three ST spots.")
    heldout_count = max(1, round(num_spots * 0.2))
    order = torch.randperm(num_spots, generator=torch.Generator().manual_seed(seed))
    return order[2 * heldout_count :], order[heldout_count : 2 * heldout_count], order[:heldout_count]


def validate_heldout_target_split(
    checkpoint: Mapping[str, Any], experiment: Mapping[str, Any], num_spots: int, *, split_seed: int,
) -> list[np.ndarray]:
    """Require the complete, reproducible ST partitions for Experiment B."""
    split = experiment.get("target_spot_split", {})
    if (
        experiment.get("training_domain") != "target"
        or checkpoint.get("training_domain") != "target"
        or split.get("protocol") != TARGET_HELD_OUT_SPOTS
        or checkpoint.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS) != TARGET_HELD_OUT_SPOTS
        or split.get("seed") != split_seed
        or experiment.get("settings", {}).get("split_seed") != split_seed
        or checkpoint.get("training_settings", {}).get("split_seed") != split_seed
    ):
        raise ValueError("Experiment B requires target-trained weights and the shared 60/20/20 split seed.")
    partitions = target_spot_partitions(checkpoint, num_spots)
    expected = split_target_spots(num_spots, seed=split_seed)
    if any(not np.array_equal(np.sort(actual), np.sort(wanted.numpy()))
           for actual, wanted in zip(partitions, expected)):
        raise ValueError(
            "Saved ST partitions do not match the complete 60/20/20 split. "
            "For Flow, train without --all-target-spots or --max-train-samples "
            "and set --validation-max-samples high enough to cover the validation pool."
        )
    return partitions


def _resolve_input_paths(
    dataset: str,
    data_root: str,
    sc_path: Optional[str],
    spatial_path: Optional[str],
):
    try:
        from .Dataloader import resolve_dataset_paths
    except ImportError:
        from Dataloader import resolve_dataset_paths

    if (sc_path is None) != (spatial_path is None):
        raise ValueError("--sc-path and --spatial-path must be provided together.")
    resolved = resolve_dataset_paths(dataset, data_root)
    if sc_path is not None:
        return Path(sc_path), Path(spatial_path), resolved.dataset
    return resolved.sc_h5ad, resolved.spatial_h5ad, resolved.dataset


def _is_validation_performance(value: object, evaluation_domain: str) -> bool:
    if not isinstance(value, Mapping):
        return False
    context = value.get("context")
    return bool(
        isinstance(context, Mapping)
        and context.get("evaluation_domain") == evaluation_domain
        and context.get("evaluation_role") == "checkpoint_filter"
        and value.get("quality_gate_applied") is True
        and isinstance(value.get("passed"), bool)
    )


def _is_report_only_performance(value: object, evaluation_domain: str) -> bool:
    if not isinstance(value, Mapping):
        return False
    context = value.get("context")
    return bool(
        isinstance(context, Mapping)
        and context.get("evaluation_domain") == evaluation_domain
        and context.get("evaluation_role") == "report_only"
        and value.get("quality_gate_applied") is False
        and value.get("passed") is None
    )


def _validated_saved_indices(
    value: object,
    *,
    name: str,
    upper_bound: int,
) -> torch.Tensor:
    if value is None:
        raise ValueError(f"Checkpoint is missing saved {name}.")
    indices = torch.as_tensor(value, dtype=torch.long).cpu().reshape(-1)
    if indices.numel() < 1:
        raise ValueError(f"Checkpoint {name} must be non-empty.")
    if int(indices.min()) < 0 or int(indices.max()) >= upper_bound:
        raise ValueError(f"Checkpoint {name} contains out-of-range indices.")
    if torch.unique(indices).numel() != indices.numel():
        raise ValueError(f"Checkpoint {name} contains duplicate indices.")
    return indices


def reevaluate_source_flow_run(
    run_dir: str,
    *,
    device: Optional[str] = None,
    fold: Optional[int] = None,
    sc_path: Optional[str] = None,
    spatial_path: Optional[str] = None,
    force_evaluation: bool = False,
    fail_on_performance: bool = True,
) -> Path:
    """Recompute the evaluations defined by the saved run's spot protocol.

    The saved model and optimizer states are never trained or modified.  The
    checkpoint file is atomically rewritten only to attach evaluation metadata.
    """

    try:
        from .Dataloader import (
            LEGACY_PREPROCESSING,
            GeneFold,
            build_fold_data,
            get_data_loader,
            load_paired_h5ad,
            preprocess_pair,
        )
        from .utils import load_json, resolve_device, save_json, sha256_file
    except ImportError:
        from Dataloader import (
            LEGACY_PREPROCESSING,
            GeneFold,
            build_fold_data,
            get_data_loader,
            load_paired_h5ad,
            preprocess_pair,
        )
        from utils import load_json, resolve_device, save_json, sha256_file

    root = Path(run_dir).expanduser().resolve()
    experiment_path = root / "experiment.json"
    data_info_path = root / "data_info.json"
    folds_path = root / "gene_folds.json"
    checkpoint_dir = root / "checkpoints"
    for required in (experiment_path, data_info_path, folds_path, checkpoint_dir):
        if not required.exists():
            raise FileNotFoundError(
                f"Required source-flow artifact not found: {required}"
            )

    experiment = load_json(experiment_path)
    data_info = load_json(data_info_path)
    fold_records = load_json(folds_path)
    if experiment.get("method") != "source_flow":
        raise ValueError(f"Run is not a source_flow experiment: {root}")
    flow_mode = source_flow_mode(experiment.get("model", {}))
    training_domain = experiment.get("training_domain", "source")
    if training_domain not in ("source", "target"):
        raise ValueError(f"Unknown training domain in {experiment_path}.")
    target_training = training_domain == "target"
    target_spot_protocol = experiment.get("target_spot_split", {}).get(
        "protocol", TARGET_HELD_OUT_SPOTS
    )
    all_target_spots = target_training and target_spot_protocol == TARGET_ALL_SPOTS
    validation_domain = f"{training_domain}_validation"
    validation_key = "target_validation_performance" if target_training else "source_performance"
    report_domain = "target_test" if target_training else "target_spatial"
    if all_target_spots:
        report_domain = "target_all_spots"
    report_key = "target_test_performance" if target_training else "target_transfer_performance"
    validation_summary = validation_key if target_training else "source_flow_performance"
    if not isinstance(fold_records, list) or not fold_records:
        raise ValueError("gene_folds.json must contain a non-empty list.")
    if (sc_path is None) != (spatial_path is None):
        raise ValueError("--sc-path and --spatial-path must be provided together.")

    resolved_sc = Path(sc_path or data_info["sc_h5ad"]).expanduser()
    resolved_spatial = Path(spatial_path or data_info["spatial_h5ad"]).expanduser()
    if sha256_file(resolved_sc) != data_info["sc_sha256"]:
        raise ValueError("scRNA H5AD hash differs from the original training input.")
    if sha256_file(resolved_spatial) != data_info["spatial_sha256"]:
        raise ValueError("Spatial H5AD hash differs from the original training input.")

    run_settings = experiment.get("settings")
    if not isinstance(run_settings, Mapping):
        raise ValueError("experiment.json has no valid source-flow settings.")
    defaults = SourceFlowTrainSettings()
    augment_source = experiment.get("augment_source", True)
    resolved_device = resolve_device(device)
    adata_seq, adata_spatial = load_paired_h5ad(resolved_sc, resolved_spatial)
    prepared = preprocess_pair(
        adata_seq,
        adata_spatial,
        method="stdiff",
        noise_std=float(run_settings.get("noise_std", defaults.noise_std)),
        augment_source=augment_source,
        leiden_random_state=int(run_settings.get("split_seed", defaults.split_seed)),
        preprocessing=experiment.get("preprocessing", LEGACY_PREPROCESSING),
    )
    genes = [str(value) for value in prepared.genes]
    if genes != list(data_info["genes"]):
        raise ValueError("Gene order differs from the original source-flow run.")

    selected_records = [
        record
        for record in fold_records
        if fold is None or int(record["fold"]) == int(fold)
    ]
    if not selected_records:
        raise ValueError(f"fold must identify one of the saved folds, got {fold}.")

    processed_folds: list[int] = []
    skipped_folds: list[int] = []
    failed_folds: list[int] = []
    for record in selected_records:
        fold_number = int(record["fold"])
        checkpoint_path = checkpoint_dir / f"fold_{fold_number:02d}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Source-flow checkpoint not found: {checkpoint_path}"
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("method") != "source_flow":
            raise ValueError(f"Checkpoint is not source_flow: {checkpoint_path}")
        if checkpoint.get("training_domain", "source") != training_domain:
            raise ValueError(f"Checkpoint training domain mismatch: {checkpoint_path}")
        if source_flow_mode(checkpoint.get("model_config", {})) != flow_mode:
            raise ValueError(f"Checkpoint flow mode mismatch: {checkpoint_path}")
        if checkpoint.get("training_status") == "training_in_progress":
            raise ValueError(f"Fold {fold_number} is unfinished. Continue with --resume.")
        if int(checkpoint.get("fold", -1)) != fold_number:
            raise ValueError(f"Checkpoint fold mismatch: {checkpoint_path}")
        if checkpoint.get("preprocessing", LEGACY_PREPROCESSING) != experiment.get(
            "preprocessing", LEGACY_PREPROCESSING
        ):
            raise ValueError(f"Checkpoint preprocessing mismatch: {checkpoint_path}")
        if checkpoint.get("augment_source", True) != augment_source:
            raise ValueError(f"Checkpoint source augmentation mismatch: {checkpoint_path}")
        if list(checkpoint.get("genes", [])) != genes:
            raise ValueError(f"Checkpoint gene order mismatch: {checkpoint_path}")
        if target_training and checkpoint.get(
            "target_spot_protocol", TARGET_HELD_OUT_SPOTS
        ) != target_spot_protocol:
            raise ValueError(f"Checkpoint target spot protocol mismatch: {checkpoint_path}")
        all_spot_partitions = (
            target_spot_partitions(checkpoint, adata_spatial.n_obs)
            if all_target_spots else None
        )

        validation_performance = checkpoint.get(validation_key)
        report_performance = checkpoint.get(report_key)
        if (
            not force_evaluation
            and (
                all_target_spots
                or _is_validation_performance(validation_performance, validation_domain)
            )
            and _is_report_only_performance(report_performance, report_domain)
        ):
            skipped_folds.append(fold_number)
            _remove_latest_checkpoint(_latest_checkpoint_path(root, fold_number))
            if not all_target_spots and validation_performance.get("passed") is not True:
                failed_folds.append(fold_number)
            print(
                f"[evaluation-only] fold {fold_number}: current evaluations "
                "already exist; skipped."
            )
            continue

        test_indices = np.asarray(record["test_indices"], dtype=np.int64)
        train_gene_indices = np.asarray(
            record.get(
                "train_indices",
                np.setdiff1d(np.arange(len(genes)), test_indices),
            ),
            dtype=np.int64,
        )
        current_fold = GeneFold(
            fold=fold_number,
            train_indices=train_gene_indices,
            test_indices=test_indices,
            train_genes=tuple(genes[index] for index in train_gene_indices),
            test_genes=tuple(genes[index] for index in test_indices),
        )
        fold_data = build_fold_data(prepared, current_fold, method="stdiff")
        if flow_mode == MISSING_ONLY_FLOW and not np.array_equal(
            checkpoint.get("mask"), fold_data.mask
        ):
            raise ValueError(f"Checkpoint observed-gene mask mismatch: {checkpoint_path}")
        if target_training:
            domain_expression = fold_data.spatial_expression
            domain_condition = fold_data.spatial_condition
            domain_names = np.asarray(prepared.adata_spatial.obs_names)
        else:
            domain_expression = fold_data.train_expression
            domain_condition = fold_data.train_condition
            domain_names = np.asarray(prepared.adata_seq.obs_names)
        if all_spot_partitions is not None:
            train_indices, validation_indices, _ = map(torch.as_tensor, all_spot_partitions)
        else:
            train_indices = _validated_saved_indices(
                checkpoint.get("train_indices"),
                name="train_indices",
                upper_bound=len(domain_expression),
            )
            validation_indices = _validated_saved_indices(
                checkpoint.get("validation_indices"),
                name="validation_indices",
                upper_bound=len(domain_expression),
            )
            if torch.isin(train_indices, validation_indices).any():
                raise ValueError("Saved training and validation indices overlap.")

        checkpoint_settings = checkpoint.get("training_settings")
        if not isinstance(checkpoint_settings, Mapping):
            checkpoint_settings = run_settings

        def setting(name: str) -> Any:
            return checkpoint_settings.get(
                name, run_settings.get(name, getattr(defaults, name))
            )

        validation_batch_size = int(setting("validation_batch_size"))
        validation_num_noise_samples = int(setting("validation_num_noise_samples"))
        validation_ode_steps = int(setting("validation_ode_steps"))
        max_validation_relative_mse = float(setting("max_validation_relative_mse"))
        min_validation_spcc = float(setting("min_validation_spcc"))
        model_seed = int(setting("model_seed"))
        num_workers = int(setting("num_workers"))

        train_expression = domain_expression[train_indices.numpy()]
        validation_expression = domain_expression[validation_indices.numpy()]
        validation_condition = domain_condition[validation_indices.numpy()]
        validation_dataloader = None if all_target_spots else get_data_loader(
            validation_expression,
            validation_condition,
            batch_size=validation_batch_size,
            is_shuffle=False,
            seed=model_seed,
            num_workers=num_workers,
        )
        resolved_model_config = source_flow_model_config_from_checkpoint(checkpoint)
        model = build_source_flow_model(
            resolved_model_config, observed_mask=fold_data.mask
        ).to(resolved_device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        checkpoint["model_config"] = resolved_model_config
        freeze_source_flow_model(model)
        validation_cfm_loss = None if all_target_spots else evaluate_flow_matching_loss(
            model,
            validation_dataloader,
            device=resolved_device,
            seed=model_seed + 10_000 + fold_number,
        )
        print(f"[evaluation-only] fold {fold_number}: evaluating saved weights.")
        validation_performance = None if all_target_spots else evaluate_flow_imputation(
            model,
            torch.as_tensor(validation_expression),
            torch.as_tensor(validation_condition),
            target_gene_indices=test_indices,
            baseline_mean=torch.as_tensor(train_expression.mean(axis=0)),
            genes=genes,
            spot_names=domain_names[validation_indices.numpy()].tolist(),
            validation_cfm_loss=validation_cfm_loss,
            device=resolved_device,
            batch_size=validation_batch_size,
            num_noise_samples=validation_num_noise_samples,
            seed=model_seed + 20_000 + fold_number,
            ode_method="rk4",
            ode_steps=validation_ode_steps,
            ode_rtol=1e-5,
            ode_atol=1e-5,
            max_relative_mse=max_validation_relative_mse,
            min_median_spcc=min_validation_spcc,
            output_dir=root / validation_key / f"fold_{fold_number:02d}",
            metadata={
                "evaluation_domain": validation_domain,
                "evaluation_role": "checkpoint_filter",
                "baseline": f"{training_domain}_training_gene_mean",
                "target_missing_truth_used_for_filtering": target_training,
                "evaluation_only_revalidation": True,
            },
            apply_quality_gate=True,
        ).metrics

        saved_target_indices = checkpoint.get(
            "target_transfer_spot_indices",
            checkpoint.get("performance_spot_indices"),
        )
        if saved_target_indices is None and not target_training:
            target_generator = torch.Generator(device="cpu").manual_seed(
                model_seed + 30_000 + fold_number
            )
            target_transfer_indices = torch.randperm(
                len(fold_data.spatial_expression), generator=target_generator
            )[: int(setting("validation_max_samples"))]
        else:
            target_transfer_indices = _validated_saved_indices(
                saved_target_indices,
                name="target_transfer_spot_indices",
                upper_bound=len(fold_data.spatial_expression),
            )
        if target_training and not all_target_spots and torch.isin(
            target_transfer_indices, torch.cat((train_indices, validation_indices))
        ).any():
            raise ValueError("Saved target test indices overlap training or validation.")
        report_performance = evaluate_flow_imputation(
            model,
            torch.as_tensor(
                fold_data.spatial_expression[target_transfer_indices.numpy()]
            ),
            torch.as_tensor(
                fold_data.spatial_condition[target_transfer_indices.numpy()]
            ),
            target_gene_indices=test_indices,
            baseline_mean=torch.as_tensor(train_expression.mean(axis=0)),
            genes=genes,
            spot_names=np.asarray(prepared.adata_spatial.obs_names)[
                target_transfer_indices.numpy()
            ].tolist(),
            validation_cfm_loss=validation_cfm_loss,
            device=resolved_device,
            batch_size=validation_batch_size,
            num_noise_samples=validation_num_noise_samples,
            seed=model_seed + 40_000 + fold_number,
            ode_method="rk4",
            ode_steps=validation_ode_steps,
            ode_rtol=1e-5,
            ode_atol=1e-5,
            max_relative_mse=max_validation_relative_mse,
            min_median_spcc=min_validation_spcc,
            output_dir=(
                root / report_key / f"fold_{fold_number:02d}"
            ),
            metadata={
                "evaluation_domain": report_domain,
                "evaluation_role": "report_only",
                "baseline": f"{training_domain}_training_gene_mean",
                "used_for_checkpoint_filtering": False,
                "used_for_model_selection": False,
                "used_as_adaptation_signal": False,
                "missing_gene_truth_usage": (
                    "supervised_training_and_offline_evaluation"
                    if all_target_spots else "offline_evaluation_only"
                ),
                "evaluation_only_revalidation": True,
            },
            apply_quality_gate=False,
        ).metrics

        legacy_performance = checkpoint.get("performance")
        if (
            not target_training
            and isinstance(legacy_performance, Mapping)
            and not _is_validation_performance(legacy_performance, validation_domain)
            and "legacy_target_filter_performance" not in checkpoint
        ):
            checkpoint["legacy_target_filter_performance"] = dict(legacy_performance)
        checkpoint[validation_key] = validation_performance
        checkpoint[report_key] = report_performance
        checkpoint["target_transfer_spot_indices"] = target_transfer_indices
        checkpoint["performance"] = validation_performance
        checkpoint["augment_source"] = augment_source
        checkpoint["training_domain"] = training_domain
        checkpoint["training_status"] = "complete"
        checkpoint["evaluation_only_revalidation"] = {
            "weights_retrained": False,
            "optimizer_steps": 0,
            f"{training_domain}_split": (
                TARGET_ALL_SPOTS if all_target_spots else "saved_train_validation_indices"
            ),
            "legacy_target_performance_preserved": (
                "legacy_target_filter_performance" in checkpoint
            ),
        }
        _atomic_torch_save(checkpoint, checkpoint_path)
        _remove_latest_checkpoint(_latest_checkpoint_path(root, fold_number))
        processed_folds.append(fold_number)
        if validation_performance is not None and validation_performance.get("passed") is not True:
            failed_folds.append(fold_number)

    all_validation_performance: dict[str, dict[str, object]] = {}
    all_report_performance: dict[str, dict[str, object]] = {}
    remaining_unvalidated_folds: list[int] = []
    for record in fold_records:
        fold_number = int(record["fold"])
        checkpoint_path = checkpoint_dir / f"fold_{fold_number:02d}.pt"
        if not checkpoint_path.is_file():
            remaining_unvalidated_folds.append(fold_number)
            continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("training_domain", "source") != training_domain:
            raise ValueError(f"Checkpoint training domain mismatch: {checkpoint_path}")
        if source_flow_mode(checkpoint.get("model_config", {})) != flow_mode:
            raise ValueError(f"Checkpoint flow mode mismatch: {checkpoint_path}")
        validation_performance = checkpoint.get(validation_key)
        report_performance = checkpoint.get(report_key)
        if _is_validation_performance(validation_performance, validation_domain):
            all_validation_performance[f"fold_{fold_number:02d}"] = dict(
                validation_performance
            )
        elif not all_target_spots:
            remaining_unvalidated_folds.append(fold_number)
        if _is_report_only_performance(report_performance, report_domain):
            all_report_performance[f"fold_{fold_number:02d}"] = dict(report_performance)
        elif all_target_spots:
            remaining_unvalidated_folds.append(fold_number)

    save_json(all_validation_performance, root / f"{validation_summary}.json")
    save_json(all_report_performance, root / f"{report_key}.json")
    algorithm_notes = experiment.setdefault("algorithm_notes", {})
    algorithm_notes["checkpoint_filtering_domain"] = None if all_target_spots else validation_domain
    algorithm_notes[f"{report_key.removesuffix('_performance')}_evaluation"] = "report_only"
    algorithm_notes["evaluation_only_revalidation_supported"] = True
    save_json(experiment, experiment_path)
    save_json(
        {
            "mode": "evaluation_only",
            "weights_retrained": False,
            "optimizer_steps": 0,
            "processed_folds": processed_folds,
            "skipped_folds": skipped_folds,
            "failed_folds": sorted(set(failed_folds)),
            "remaining_unvalidated_folds": remaining_unvalidated_folds,
            "force_evaluation": force_evaluation,
        },
        root / f"{training_domain}_flow_revalidation.json",
    )
    if failed_folds and fail_on_performance:
        raise RuntimeError(
            f"{validation_domain} checkpoint performance gate failed for folds "
            f"{sorted(set(failed_folds))}; weights were not retrained."
        )
    return root


def train_source_flow_experiment(
    *,
    output_dir: str,
    dataset: str = "dataset5",
    data_root: str = "/Dataset/yezhong/ai4bio/stDiff_dataset",
    sc_path: Optional[str] = None,
    spatial_path: Optional[str] = None,
    device: Optional[str] = None,
    settings: Optional[SourceFlowTrainSettings] = None,
    fold: Optional[int] = None,
    start_fold: Optional[int] = None,
    max_train_samples: Optional[int] = None,
    allow_existing: bool = False,
    resume: bool = False,
    checkpoint_every: int = 1,
    all_target_spots: bool = False,
) -> Path:
    """Train one or all folds in the configured source or target domain."""

    if not isinstance(checkpoint_every, int) or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer.")

    try:
        from .Dataloader import (
            GENE_LOCAL_PREPROCESSING,
            build_fold_data,
            build_gene_folds,
            fold_records,
            get_data_loader,
            load_paired_h5ad,
            preprocess_pair,
        )
        from .utils import (
            ensure_output_dir,
            environment_snapshot,
            load_json,
            resolve_device,
            save_json,
            set_seed,
            sha256_file,
        )
    except ImportError:
        from Dataloader import (
            GENE_LOCAL_PREPROCESSING,
            build_fold_data,
            build_gene_folds,
            fold_records,
            get_data_loader,
            load_paired_h5ad,
            preprocess_pair,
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

    configuration = settings or SourceFlowTrainSettings()
    configuration.validate()
    training_domain = configuration.training_domain
    target_training = training_domain == "target"
    if all_target_spots:
        if not target_training:
            raise ValueError("--all-target-spots requires --training-domain target.")
        if max_train_samples is not None or configuration.early_stopping_patience:
            raise ValueError("--all-target-spots requires full training rows and a fixed epoch count.")
    target_spot_protocol = TARGET_ALL_SPOTS if all_target_spots else TARGET_HELD_OUT_SPOTS
    validation_domain = f"{training_domain}_validation"
    validation_key = "target_validation_performance" if target_training else "source_performance"
    report_domain = "target_test" if target_training else "target_spatial"
    if all_target_spots:
        report_domain = "target_all_spots"
    report_key = "target_test_performance" if target_training else "target_transfer_performance"
    validation_summary = validation_key if target_training else "source_flow_performance"
    checkpoint_selection = "last_epoch" if all_target_spots else f"best_{training_domain}_validation_loss"
    resolved_device = resolve_device(device)
    distributed = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    world_size = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    primary = rank == 0
    if configuration.batch_size % world_size:
        raise ValueError(
            "--batch-size must be divisible by the number of training processes."
        )
    batch_size_per_process = configuration.batch_size // world_size
    resolved_amp_dtype = resolve_amp_dtype(resolved_device, configuration.amp_mode)
    compiled_backward_autocast = _configure_compiled_backward_autocast(
        compile_model=configuration.compile_model,
        amp_dtype=resolved_amp_dtype,
    )
    numerical_contract = {
        "version": 1,
        "requested_amp_mode": configuration.amp_mode,
        "resolved_amp_dtype": (
            None
            if resolved_amp_dtype is None
            else str(resolved_amp_dtype).removeprefix("torch.")
        ),
        "torch_compile": configuration.compile_model,
        "compiled_backward_autocast": compiled_backward_autocast,
        "loss_finite_check": True,
        "gradient_finite_check": True,
        "parameter_finite_check": True,
        "validation_finite_check": not all_target_spots,
    }
    if distributed:
        # All workers must apply the same precision and loss scaling before DDP
        # averages their gradients. In particular, auto may differ across GPUs.
        precision = [None] * world_size
        dist.all_gather_object(precision, resolved_amp_dtype)
        if any(dtype != resolved_amp_dtype for dtype in precision):
            raise ValueError("GPUs resolved different AMP dtypes. Set --amp fp16 or off.")
        numerical_contract.update(
            world_size=world_size, batch_size_per_process=batch_size_per_process
        )
        if primary:
            print(
                f"Source Flow DDP: {world_size} processes, "
                f"global batch {configuration.batch_size}, "
                f"batch per process {batch_size_per_process}, "
                f"validation batch {configuration.validation_batch_size}.",
                flush=True,
            )
    destination = Path(output_dir).expanduser().resolve()
    if primary:
        if resume and not (destination / "experiment.json").is_file():
            raise FileNotFoundError(f"--resume requires an existing run: {destination}")
        has_only_lock = destination.is_dir() and all(
            entry.name == _RUN_LOCK_NAME for entry in destination.iterdir()
        )
        ensure_output_dir(destination, allow_existing=allow_existing or resume or has_only_lock)
    checkpoint_dir = destination / "checkpoints"
    history_dir = destination / "training_history"
    sc_file, spatial_file, dataset_name = _resolve_input_paths(
        dataset, data_root, sc_path, spatial_path
    )
    adata_seq, adata_spatial = load_paired_h5ad(sc_file, spatial_file)
    prepared = preprocess_pair(
        adata_seq,
        adata_spatial,
        method="stdiff",
        noise_std=configuration.noise_std,
        augment_source=configuration.augment_source,
        leiden_random_state=configuration.split_seed,
        preprocessing=GENE_LOCAL_PREPROCESSING,
    )
    folds = build_gene_folds(
        prepared.genes,
        n_splits=configuration.n_splits,
        random_state=configuration.split_seed,
    )
    if fold is not None and start_fold is not None:
        raise ValueError("fold and start_fold are mutually exclusive.")
    if fold is not None:
        selected_folds = [item for item in folds if item.fold == fold]
        if not selected_folds:
            raise ValueError(f"fold must be in [1,{len(folds)}], got {fold}.")
    elif start_fold is not None:
        if not 1 <= start_fold <= len(folds):
            raise ValueError(
                f"start_fold must be in [1,{len(folds)}], got {start_fold}."
            )
        selected_folds = [item for item in folds if item.fold >= start_fold]
    else:
        selected_folds = folds

    data_info = {
        "dataset": dataset_name,
        "sc_h5ad": str(sc_file),
        "spatial_h5ad": str(spatial_file),
        "sc_sha256": sha256_file(sc_file) if primary else None,
        "spatial_sha256": sha256_file(spatial_file) if primary else None,
        "sc_shape_raw": list(adata_seq.shape),
        "spatial_shape_raw": list(adata_spatial.shape),
        "sc_shape_after_augmentation": list(prepared.seq_array.shape),
        "genes": prepared.genes.tolist(),
    }

    model_config = {
        "architecture": GENE_ATTENTION_ARCHITECTURE,
        "flow_mode": configuration.flow_mode,
        "input_size": len(prepared.genes),
        "condition_size": len(prepared.genes),
        "hidden_size": configuration.hidden_size,
        "depth": configuration.depth,
        "num_heads": configuration.num_heads,
        "classes": 6,
        "mlp_ratio": configuration.mlp_ratio,
        "time_embedding_scale": configuration.time_embedding_scale,
    }
    training_settings = asdict(configuration)
    experiment = {
        "method": "source_flow",
        "preprocessing": GENE_LOCAL_PREPROCESSING,
        "augment_source": configuration.augment_source,
        "training_domain": training_domain,
        "dataset": dataset_name,
        "output_dir": str(destination),
        "device": str(resolved_device),
        "settings": training_settings,
        # The save interval can change when resuming the same experiment.
        "checkpoint_every": checkpoint_every,
        "max_train_samples": max_train_samples,
        "model": model_config,
        "environment": environment_snapshot() if primary else None,
        "numerical_training_contract": numerical_contract,
        "algorithm_notes": {
            "flow_mode": configuration.flow_mode,
            "source_distribution": "standard_normal",
            "probability_path": "linear",
            "path_schedule": "alpha_t=t,sigma_t=1-t",
            "objective": "conditional_flow_matching_velocity_mse",
            "source_model_architecture": GENE_ATTENTION_ARCHITECTURE,
            "attention_axis": "genes_within_spot",
            "row_separable": True,
            "training_samples": (
                "target_spatial_train" if target_training else "source_scRNA_only"
            ),
            "condition": f"existing_fold_masked_{training_domain}_expression",
            "spatial_targets_used_for_training": target_training,
            "checkpoint_filtering_domain": None if all_target_spots else validation_domain,
            f"{report_key.removesuffix('_performance')}_evaluation": "report_only",
            "numerical_training_contract": numerical_contract,
            "checkpoint_selection": checkpoint_selection,
        },
    }
    if target_training:
        experiment["target_spot_split"] = {
            "protocol": target_spot_protocol,
            "seed": configuration.split_seed,
            "shared_across_gene_folds": True,
        }
    existing_experiment_path = destination / "experiment.json"
    existing_data_info_path = destination / "data_info.json"
    if primary and (allow_existing or resume) and existing_experiment_path.is_file():
        existing_experiment = load_json(existing_experiment_path)
        existing_data_info = (
            load_json(existing_data_info_path)
            if existing_data_info_path.is_file()
            else None
        )
        saved_settings = (
            existing_experiment.get("settings")
            if isinstance(existing_experiment, Mapping)
            else None
        )
        saved_augmentation = (
            existing_experiment.get("augment_source", True)
            if isinstance(existing_experiment, Mapping)
            else True
        )
        compatible = bool(
            isinstance(existing_experiment, Mapping)
            and isinstance(existing_data_info, Mapping)
            and existing_experiment.get("method") == "source_flow"
            and existing_experiment.get("preprocessing") == GENE_LOCAL_PREPROCESSING
            and existing_experiment.get("training_domain", "source") == training_domain
            and (
                not target_training
                or existing_experiment.get("target_spot_split", {}).get(
                    "protocol", TARGET_HELD_OUT_SPOTS
                ) == target_spot_protocol
            )
            and saved_augmentation == configuration.augment_source
            and isinstance(saved_settings, Mapping)
            and {
                "augment_source": saved_augmentation,
                "training_domain": "source",
                "flow_mode": FULL_GENE_FLOW,
                **saved_settings,
            }
            == training_settings
            and existing_experiment.get("max_train_samples") == max_train_samples
            and isinstance(existing_experiment.get("model"), Mapping)
            and {"flow_mode": FULL_GENE_FLOW, **existing_experiment["model"]} == model_config
            and existing_experiment.get("numerical_training_contract")
            == numerical_contract
            and existing_data_info.get("sc_sha256") == data_info["sc_sha256"]
            and existing_data_info.get("spatial_sha256") == data_info["spatial_sha256"]
            and existing_data_info.get("genes") == data_info["genes"]
        )
        if not compatible:
            if (
                isinstance(existing_experiment, Mapping)
                and isinstance(existing_experiment.get("model"), Mapping)
                and source_flow_mode(existing_experiment["model"]) != configuration.flow_mode
            ):
                raise ValueError(
                    "The existing run uses "
                    f"--flow-mode {source_flow_mode(existing_experiment['model'])}. "
                    "Use that mode to continue it, or use a fresh --output-dir."
                )
            raise ValueError(
                "Cannot reuse this output directory with artifacts created "
                "under different data, model, training, or numerical settings. "
                "Use a fresh --output-dir."
            )
    if primary:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        history_dir.mkdir(parents=True, exist_ok=True)
        for name, payload in (
            ("data_info.json", data_info),
            ("gene_folds.json", fold_records(folds)),
            ("experiment.json", experiment),
        ):
            temporary = destination / f"{name}.tmp"
            save_json(payload, temporary)
            temporary.replace(destination / name)

    all_history: list[dict[str, float]] = []
    failed_folds = []
    for current_fold in selected_folds:
        checkpoint_path = checkpoint_dir / f"fold_{current_fold.fold:02d}.pt"
        latest_path = _latest_checkpoint_path(destination, current_fold.fold)
        action = ["train"]
        if primary:
            if latest_path.is_file() and not resume:
                raise FileExistsError(f"Training state exists: {latest_path}. Use --resume.")
            if resume and checkpoint_path.is_file():
                previous = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                if (
                    previous.get("method") != "source_flow"
                    or previous.get("fold") != current_fold.fold
                    or previous.get("augment_source", True) != configuration.augment_source
                    or previous.get("training_domain", "source") != training_domain
                    or source_flow_mode(previous.get("model_config", {})) != configuration.flow_mode
                ):
                    raise ValueError(f"Source-flow checkpoint mismatch: {checkpoint_path}")
                status = previous.get("training_status", "complete")
                if status == "complete":
                    action[0] = "skip"
                    _remove_latest_checkpoint(latest_path)
                    print(f"Fold {current_fold.fold}: already complete, skipping.")
                elif status == "evaluation_pending" and not latest_path.is_file():
                    raise ValueError(
                        f"Fold {current_fold.fold} already has final weights. Run "
                        f"--evaluation-only --fold {current_fold.fold}, then resume."
                    )
                del previous
        if distributed:
            dist.broadcast_object_list(action, src=0)
        if action[0] == "skip":
            continue
        set_seed(configuration.model_seed, deterministic=configuration.deterministic)
        fold_data = build_fold_data(prepared, current_fold, method="stdiff")
        if target_training:
            domain_expression = fold_data.spatial_expression
            domain_condition = fold_data.spatial_condition
            domain_names = np.asarray(prepared.adata_spatial.obs_names)
            if all_target_spots:
                train_indices = target_transfer_indices = torch.arange(len(domain_expression))
                validation_indices = torch.empty(0, dtype=torch.long)
            else:
                train_indices, validation_indices, target_transfer_indices = split_target_spots(
                    len(domain_expression), seed=configuration.split_seed
                )
        else:
            domain_expression = fold_data.train_expression
            domain_condition = fold_data.train_condition
            domain_names = np.asarray(prepared.adata_seq.obs_names)
            split_generator = torch.Generator(device="cpu").manual_seed(
                configuration.model_seed + current_fold.fold
            )
            train_indices, validation_indices = _split_source_cells(
                len(domain_expression),
                configuration.validation_fraction,
                generator=split_generator,
                augment_source=configuration.augment_source,
            )
            target_transfer_generator = torch.Generator(device="cpu").manual_seed(
                configuration.model_seed + 30_000 + current_fold.fold
            )
            target_transfer_indices = torch.randperm(
                len(fold_data.spatial_expression), generator=target_transfer_generator
            )[: configuration.validation_max_samples]
        if max_train_samples is not None:
            if max_train_samples < 1:
                raise ValueError("max_train_samples must be positive.")
            train_indices = train_indices[:max_train_samples]
        validation_indices = validation_indices[: configuration.validation_max_samples]
        train_expression = domain_expression[train_indices.numpy()]
        train_condition = domain_condition[train_indices.numpy()]
        validation_expression = domain_expression[validation_indices.numpy()]
        validation_condition = domain_condition[validation_indices.numpy()]
        dataloader = get_data_loader(
            train_expression,
            train_condition,
            batch_size=batch_size_per_process,
            is_shuffle=True,
            seed=configuration.model_seed,
            num_workers=configuration.num_workers,
            distributed=distributed,
        )
        validation_dataloader = None if all_target_spots else get_data_loader(
            validation_expression,
            validation_condition,
            batch_size=configuration.validation_batch_size,
            is_shuffle=False,
            seed=configuration.model_seed,
            num_workers=configuration.num_workers,
        )
        model = build_source_flow_model(model_config, observed_mask=fold_data.mask)
        if distributed:
            # Keep model initialization shared and sample independent CFM noise
            # and times on each rank. Fold and sampler seeds stay shared.
            torch.manual_seed(configuration.model_seed + rank)
        fold_history_path = history_dir / f"fold_{current_fold.fold:02d}.json"
        checkpoint_metadata = {
            "preprocessing": GENE_LOCAL_PREPROCESSING,
            "augment_source": configuration.augment_source,
            "training_domain": training_domain,
            "method": "source_flow",
            "flow_matching_contract": {
                "version": 1,
                "architecture": GENE_ATTENTION_ARCHITECTURE,
                "flow_mode": configuration.flow_mode,
                "row_separable": True,
                "attention_axis": "genes_within_spot",
                "base_distribution": "standard_normal",
                "probability_path": "linear",
                "path_schedule": "alpha_t=t,sigma_t=1-t",
                "velocity_target": "z-x0",
                "time_distribution": "uniform_[0,1)",
            },
            "numerical_training_contract": numerical_contract,
            "fold": current_fold.fold,
            "test_indices": current_fold.test_indices,
            "test_genes": list(current_fold.test_genes),
            "genes": prepared.genes.tolist(),
            "mask": fold_data.mask,
            "model_config": model_config,
            "training_settings": training_settings,
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "target_transfer_spot_indices": target_transfer_indices,
            "checkpoint_selection": checkpoint_selection,
        }
        if all_target_spots:
            checkpoint_metadata["target_spot_protocol"] = target_spot_protocol

        def persist_fold_history(
            records: Sequence[Mapping[str, float]],
            *,
            fold_number: int = current_fold.fold,
            path: Path = fold_history_path,
        ) -> None:
            payload = [
                {"fold": float(fold_number), **dict(record)} for record in records
            ]
            temporary = path.with_name(f"{path.name}.tmp")
            save_json(payload, temporary)
            temporary.replace(path)

        history, optimizer = train_one_source_flow_fold(
            model,
            dataloader,
            learning_rate=configuration.learning_rate,
            epochs=configuration.epochs,
            device=resolved_device,
            show_progress=configuration.show_progress and primary,
            validation_dataloader=validation_dataloader,
            validation_seed=configuration.model_seed + 10_000 + current_fold.fold,
            amp_mode=configuration.amp_mode,
            compile_model=configuration.compile_model,
            early_stopping_patience=configuration.early_stopping_patience,
            early_stopping_min_delta=configuration.early_stopping_min_delta,
            history_callback=persist_fold_history if primary else None,
            checkpoints=_FoldCheckpoints(
                latest_path, checkpoint_path, checkpoint_metadata, resume,
                every=checkpoint_every,
            ),
        )
        if not primary:
            del model, optimizer
            dist.barrier()
            continue
        for record in history:
            all_history.append({"fold": float(current_fold.fold), **record})
        selected_records = [
            record for record in history if record.get("selected_checkpoint") == 1.0
        ]
        if len(selected_records) != 1:
            raise RuntimeError("Training history does not identify one selected epoch.")
        selected_record = selected_records[0]
        selected_epoch = int(selected_record["epoch"])
        stopped_epoch = int(history[-1]["epoch"])
        checkpoint = {
            **checkpoint_metadata,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "optimizer_state_reset_after_best_restore": selected_epoch != stopped_epoch,
            "training_status": "evaluation_pending",
            "epoch": selected_epoch,
            "validation_cfm_loss": selected_record.get("validation_flow_matching_loss"),
            "training_stopped_epoch": stopped_epoch,
        }
        # Persist finite trained weights before ODE/metric evaluation.  If an
        # evaluation process fails, --evaluation-only can finish this fold
        # without repeating training.
        _atomic_torch_save(checkpoint, checkpoint_path)
        validation_performance = None if all_target_spots else evaluate_flow_imputation(
            model,
            torch.as_tensor(validation_expression),
            torch.as_tensor(validation_condition),
            target_gene_indices=current_fold.test_indices,
            baseline_mean=torch.as_tensor(train_expression.mean(axis=0)),
            genes=prepared.genes.tolist(),
            spot_names=domain_names[validation_indices.numpy()].tolist(),
            validation_cfm_loss=checkpoint["validation_cfm_loss"],
            device=resolved_device,
            batch_size=configuration.validation_batch_size,
            num_noise_samples=configuration.validation_num_noise_samples,
            seed=configuration.model_seed + 20_000 + current_fold.fold,
            ode_method="rk4",
            ode_steps=configuration.validation_ode_steps,
            ode_rtol=1e-5,
            ode_atol=1e-5,
            max_relative_mse=configuration.max_validation_relative_mse,
            min_median_spcc=configuration.min_validation_spcc,
            output_dir=(
                destination / validation_key / f"fold_{current_fold.fold:02d}"
            ),
            metadata={
                "evaluation_domain": validation_domain,
                "evaluation_role": "checkpoint_filter",
                "baseline": f"{training_domain}_training_gene_mean",
                "target_missing_truth_used_for_filtering": target_training,
            },
            apply_quality_gate=True,
        ).metrics
        report_performance = evaluate_flow_imputation(
            model,
            torch.as_tensor(
                fold_data.spatial_expression[target_transfer_indices.numpy()]
            ),
            torch.as_tensor(
                fold_data.spatial_condition[target_transfer_indices.numpy()]
            ),
            target_gene_indices=current_fold.test_indices,
            baseline_mean=torch.as_tensor(train_expression.mean(axis=0)),
            genes=prepared.genes.tolist(),
            spot_names=np.asarray(prepared.adata_spatial.obs_names)[
                target_transfer_indices.numpy()
            ].tolist(),
            validation_cfm_loss=checkpoint["validation_cfm_loss"],
            device=resolved_device,
            batch_size=configuration.validation_batch_size,
            num_noise_samples=configuration.validation_num_noise_samples,
            seed=configuration.model_seed + 40_000 + current_fold.fold,
            ode_method="rk4",
            ode_steps=configuration.validation_ode_steps,
            ode_rtol=1e-5,
            ode_atol=1e-5,
            max_relative_mse=configuration.max_validation_relative_mse,
            min_median_spcc=configuration.min_validation_spcc,
            output_dir=(
                destination
                / report_key
                / f"fold_{current_fold.fold:02d}"
            ),
            metadata={
                "evaluation_domain": report_domain,
                "evaluation_role": "report_only",
                "baseline": f"{training_domain}_training_gene_mean",
                "used_for_checkpoint_filtering": False,
                "used_for_model_selection": False,
                "used_as_adaptation_signal": False,
                "missing_gene_truth_usage": (
                    "supervised_training_and_offline_evaluation"
                    if all_target_spots else "offline_evaluation_only"
                ),
            },
            apply_quality_gate=False,
        ).metrics
        checkpoint.update(
            {
                "training_status": "complete",
                validation_key: validation_performance,
                report_key: report_performance,
                "performance": validation_performance,
            }
        )
        _atomic_torch_save(checkpoint, checkpoint_path)
        _remove_latest_checkpoint(latest_path)
        del model, optimizer, checkpoint
        if distributed:
            dist.barrier()

    if not primary:
        return destination

    history_by_fold: dict[int, list[dict[str, float]]] = {}
    aggregate_history_path = destination / "train_history.csv"
    try:
        import pandas as pd

        if (allow_existing or resume) and aggregate_history_path.is_file():
            existing_frame = pd.read_csv(aggregate_history_path)
            if "fold" in existing_frame:
                for fold_number, frame in existing_frame.groupby("fold"):
                    records = frame.to_dict(orient="records")
                    if all(
                        np.isfinite(float(record["flow_matching_loss"]))
                        and (
                            all_target_spots
                            or np.isfinite(float(record["validation_flow_matching_loss"]))
                        )
                        for record in records
                    ):
                        history_by_fold[int(fold_number)] = records
        for history_path in sorted(history_dir.glob("fold_*.json")):
            records = load_json(history_path)
            if not isinstance(records, list) or not records:
                raise ValueError(f"Invalid fold history: {history_path}")
            fold_number = int(float(records[0]["fold"]))
            history_by_fold[fold_number] = records
        all_history = [
            record
            for fold_number in sorted(history_by_fold)
            for record in history_by_fold[fold_number]
        ]
        pd.DataFrame(all_history).to_csv(aggregate_history_path, index=False)
    except ImportError:
        np.savetxt(
            aggregate_history_path,
            np.asarray(
                [
                    [
                        record["fold"],
                        record["epoch"],
                        record["flow_matching_loss"],
                        record.get("validation_flow_matching_loss", np.nan),
                        record["selected_checkpoint"],
                    ]
                    for record in all_history
                ]
            ),
            delimiter=",",
            header=(
                "fold,epoch,flow_matching_loss,"
                "validation_flow_matching_loss,selected_checkpoint"
            ),
            comments="",
        )

    # Rebuild summaries from every complete checkpoint so a targeted rerun
    # (for example, --fold 2 --allow-existing) does not erase fold 1 metadata.
    all_validation_performance = {}
    all_report_performance = {}
    failed_folds = []
    for fold_record in folds:
        fold_number = int(fold_record.fold)
        saved_checkpoint_path = checkpoint_dir / f"fold_{fold_number:02d}.pt"
        if not saved_checkpoint_path.is_file():
            continue
        saved_checkpoint = torch.load(
            saved_checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if saved_checkpoint.get("training_domain", "source") != training_domain:
            raise ValueError(f"Checkpoint training domain mismatch: {saved_checkpoint_path}")
        if source_flow_mode(saved_checkpoint.get("model_config", {})) != configuration.flow_mode:
            raise ValueError(f"Checkpoint flow mode mismatch: {saved_checkpoint_path}")
        if saved_checkpoint.get("training_status", "complete") != "complete":
            continue
        validation_record = saved_checkpoint.get(validation_key)
        report_record = saved_checkpoint.get(report_key)
        key = f"fold_{fold_number:02d}"
        if _is_validation_performance(validation_record, validation_domain):
            all_validation_performance[key] = dict(validation_record)
            if validation_record.get("passed") is not True:
                failed_folds.append(fold_number)
        if _is_report_only_performance(report_record, report_domain):
            all_report_performance[key] = dict(report_record)
    save_json(
        all_validation_performance,
        destination / f"{validation_summary}.json",
    )
    save_json(
        all_report_performance,
        destination / f"{report_key}.json",
    )
    if failed_folds and configuration.fail_on_performance:
        raise RuntimeError(
            f"{validation_domain} checkpoint performance gate failed for folds "
            f"{failed_folds}; downstream loading will reject these checkpoints."
        )
    return destination


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train row-separable per-spot gene-attention conditional "
            "flow-matching models."
        )
    )
    parser.add_argument("--dataset", default="dataset5")
    parser.add_argument("--data-root", default="/Dataset/yezhong/ai4bio/stDiff_dataset")
    parser.add_argument("--sc-path", default=None)
    parser.add_argument("--spatial-path", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--training-domain",
        choices=("source", "target"),
        default="source",
        help="Train on scRNA or on the supervised ST training split (default: source).",
    )
    parser.add_argument(
        "--flow-mode",
        choices=(MISSING_ONLY_FLOW, FULL_GENE_FLOW),
        default=MISSING_ONLY_FLOW,
        help=(
            "Generate missing genes with observed genes fixed (default: missing-only), "
            "or generate all genes."
        ),
    )
    parser.add_argument(
        "--device", default=None, help="Use --device cuda or omit it with torchrun."
    )
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Total training batch size across all GPUs.",
    )
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        metavar="EPOCHS",
        help=(
            "Save a resumable checkpoint every N epochs (default: 1) and when "
            "training ends, including early stopping. Can be changed with --resume."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--augment-source",
        action="store_true",
        help="Append one fixed-offset copy of each source cell.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=10.0,
        help="Fixed expression offset used by --augment-source.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--model-seed", type=int, default=1202)
    parser.add_argument("--time-embedding-scale", type=float, default=1000.0)
    parser.add_argument("--num-workers", type=int, default=0)
    fold_selection = parser.add_mutually_exclusive_group()
    fold_selection.add_argument("--fold", type=int, default=None)
    fold_selection.add_argument(
        "--start-fold",
        type=int,
        default=None,
        help="Train this fold and every later fold in the same run.",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--all-target-spots", action="store_true",
        help="Train a supervised target reference on all ST spots and save the last epoch.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Source validation fraction. Target training uses fixed 60/20/20 splits.",
    )
    parser.add_argument("--validation-batch-size", type=int, default=32)
    parser.add_argument("--validation-max-samples", type=int, default=512)
    parser.add_argument("--validation-num-noise-samples", type=int, default=16)
    parser.add_argument("--validation-ode-steps", type=int, default=150)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help=(
            "Stop after this many epochs without a sufficient validation "
            "CFM-loss improvement and restore the best epoch; 0 disables it."
        ),
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum validation CFM-loss decrease counted as improvement.",
    )
    parser.add_argument("--max-validation-relative-mse", type=float, default=1.0)
    parser.add_argument("--min-validation-spcc", type=float, default=0.0)
    parser.add_argument("--allow-failed-performance", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue an existing run from the latest saved epoch and skip complete folds.",
    )
    parser.add_argument(
        "--evaluation-only",
        action="store_true",
        help=(
            "Load checkpoints from --output-dir and replay validation and "
            "target reporting for the saved training domain without retraining."
        ),
    )
    parser.add_argument(
        "--force-evaluation",
        action="store_true",
        help="Recompute evaluation-only metrics even when current records exist.",
    )
    parser.add_argument(
        "--amp",
        choices=("off", "auto", "bf16", "fp16"),
        default="auto",
        help="Mixed precision mode. auto prefers BF16 on supported CUDA devices.",
    )

    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Compile the training model with torch.compile (single device).",
    )
    return parser


@record_distributed_errors
def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if args.force_evaluation and not args.evaluation_only:
        raise ValueError("--force-evaluation requires --evaluation-only.")
    if args.evaluation_only and args.start_fold is not None:
        raise ValueError("--start-fold is only available during training.")
    if args.evaluation_only:
        if args.resume:
            raise ValueError("--resume and --evaluation-only are mutually exclusive.")
        if distributed:
            raise ValueError("Run --evaluation-only with python on a single device.")
        with _lock_run_directory(args.output_dir):
            output = reevaluate_source_flow_run(
                args.output_dir,
                device=args.device,
                fold=args.fold,
                sc_path=args.sc_path,
                spatial_path=args.spatial_path,
                force_evaluation=args.force_evaluation,
                fail_on_performance=not args.allow_failed_performance,
            )
        print(output)
        return
    settings = SourceFlowTrainSettings(
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        noise_std=args.noise_std,
        augment_source=args.augment_source,
        training_domain=args.training_domain,
        flow_mode=args.flow_mode,
        n_splits=args.n_splits,
        split_seed=args.split_seed,
        model_seed=args.model_seed,
        time_embedding_scale=args.time_embedding_scale,
        num_workers=args.num_workers,
        validation_fraction=args.validation_fraction,
        validation_batch_size=args.validation_batch_size,
        validation_max_samples=args.validation_max_samples,
        validation_num_noise_samples=args.validation_num_noise_samples,
        validation_ode_steps=args.validation_ode_steps,
        max_validation_relative_mse=args.max_validation_relative_mse,
        min_validation_spcc=args.min_validation_spcc,
        fail_on_performance=not args.allow_failed_performance,
        show_progress=not args.no_progress,
        deterministic=args.deterministic,
        amp_mode=args.amp,
        compile_model=args.torch_compile,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )
    device = args.device
    if distributed:
        if device not in (None, "cuda"):
            raise ValueError(
                "With torchrun, omit --device or pass --device cuda. "
                "Use CUDA_VISIBLE_DEVICES to select GPUs."
            )
        if args.torch_compile:
            raise ValueError("Omit --torch-compile for distributed source-flow training.")
        if not dist.is_nccl_available():
            raise RuntimeError(
                "Multi-GPU training requires a PyTorch build with CUDA and NCCL."
            )
        local_rank = int(os.environ["LOCAL_RANK"])
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        if local_world_size > torch.cuda.device_count():
            raise RuntimeError("torchrun requested more workers than visible CUDA GPUs.")
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(local_rank)
        # Other ranks wait while rank 0 runs the per-fold ODE evaluation.
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    # On failure let torchrun report the error and stop peers that may be
    # waiting in a collective. Explicitly tear down on a successful run.
    run_lock = (
        _lock_run_directory(args.output_dir, create=not args.resume)
        if not distributed or dist.get_rank() == 0
        else nullcontext()
    )
    with run_lock:
        output = train_source_flow_experiment(
            output_dir=args.output_dir,
            dataset=args.dataset,
            data_root=args.data_root,
            sc_path=args.sc_path,
            spatial_path=args.spatial_path,
            device=device,
            settings=settings,
            fold=args.fold,
            start_fold=args.start_fold,
            max_train_samples=args.max_train_samples,
            allow_existing=args.allow_existing,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
            all_target_spots=args.all_target_spots,
        )
    if not distributed or dist.get_rank() == 0:
        print(output)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()


__all__ = [
    "SourceFlowTrainSettings",
    "split_target_spots",
    "train_one_source_flow_fold",
    "train_source_flow_experiment",
]
