"""Data-parallel training: one process per GPU, gradients averaged each step.

Launch through ``custom-ballspotting-multi-gpu``. With more than one visible
GPU that command starts ``torchrun`` itself. Each process trains on its own
slice of clips. ``DistributedDataParallel`` averages the gradients, so one
optimizer step matches a single process whose batch is
``train_batch_size * world_size``.

``acc_grad_iter`` still stacks steps on each GPU. The effective batch is
``train_batch_size * world_size * acc_grad_iter``. On 8 GPUs, ``acc_grad_iter``
1 keeps the effective batch of a single-GPU run that uses ``acc_grad_iter`` 8.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from custom_ballspotting.actions import (
    NUM_ACTION_CLASSES,
    NUM_BACKGROUND_CLASSES,
    NUM_HEAD_CLASSES,
    TRAINING_CE_RELATIVE_WEIGHTS,
    Action,
)
from custom_ballspotting.checkpoints import epoch_checkpoint_dirs, write_checkpoint_metadata
from custom_ballspotting.data import CustomTDeedDataset, VideoClip, build_clips, load_dataset_records
from custom_ballspotting.eval import val_map
from custom_ballspotting.model.tdeed import CustomTDeedModule
from custom_ballspotting.training import (
    TrainConfig,
    _build_loader,
    _format_duration,
    _format_step_log,
    _log_val_per_class_map,
    _print_val_per_class_map,
    _spatial_augment,
    split_by_video,
)

_STEP_LOG_PLAIN_DIVISOR = 50
_STEP_LOG_PLAIN_CAP = 256


def _use_spawn_workers() -> None:
    """Decode workers must spawn. This process has already initialized CUDA."""
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        return


def _setup_process() -> tuple[int, int, int]:
    """Return ``(rank, world_size, local_rank)`` and select this process's GPU.

    A process started without ``torchrun`` uses the one visible GPU.
    ``torchrun`` sets ``LOCAL_RANK`` and this joins that process group.
    """
    _use_spawn_workers()
    if not torch.cuda.is_available():
        raise RuntimeError("Multi-GPU training needs at least one CUDA device.")
    if "LOCAL_RANK" not in os.environ:
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = True
        return 0, 1, 0

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=12))
    torch.backends.cudnn.benchmark = True
    return dist.get_rank(), dist.get_world_size(), local_rank


def _broadcast_run(save_as: str, run_log_dir: str, rank: int, world_size: int) -> tuple[str, str]:
    """Every rank writes the same checkpoint path and TensorBoard directory."""
    if world_size == 1:
        return save_as, run_log_dir
    holder: list[str | None] = [save_as, run_log_dir] if rank == 0 else [None, None]
    dist.broadcast_object_list(holder, src=0)
    return str(holder[0]), str(holder[1])


def _build_epoch_loader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
    rank: int,
    world_size: int,
    shuffle: bool,
    drop_last: bool,
    seed: int,
) -> tuple[DataLoader, DistributedSampler | None]:
    if world_size == 1:
        return (
            _build_loader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=True,
            ),
            None,
        )
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )
    kwargs: dict = {
        "batch_size": batch_size,
        "sampler": sampler,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["multiprocessing_context"] = torch.multiprocessing.get_context("spawn")
    return DataLoader(dataset, **kwargs), sampler


def _raw_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def _mean_loss(total_loss: float, steps: int, device: str, world_size: int) -> float:
    if world_size == 1:
        return total_loss / steps if steps > 0 else float("nan")
    # Every rank must enter this collective, including ranks whose loader was empty.
    packed = torch.tensor([total_loss, float(steps)], dtype=torch.float64, device=device)
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    count = float(packed[1].item())
    if count <= 0:
        return float("nan")
    return float(packed[0].item() / count)


@contextlib.contextmanager
def _silence(enabled: bool):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _run_epoch(
    model,
    loader,
    device,
    action_class_weights,
    *,
    rank: int,
    world_size: int,
    optimizer=None,
    scaler=None,
    scheduler=None,
    acc_grad_iter: int = 1,
    epoch_index: int | None = None,
    nr_epochs: int | None = None,
    phase: str = "train",
    writer: SummaryWriter | None = None,
    log_every_steps: int = 1,
    profile_steps: int = 0,
    camera_move_proba: float = 0.0,
    crop_proba: float = 0.0,
) -> float:
    training = optimizer is not None
    log = rank == 0
    model.train(training)
    total_loss = 0.0
    log_every_steps = max(1, log_every_steps)
    if training:
        optimizer.zero_grad()
    context = torch.enable_grad() if training else torch.no_grad()
    if epoch_index is not None and nr_epochs is not None:
        tqdm_desc = f"{phase} epoch {epoch_index + 1}/{nr_epochs}"
    else:
        tqdm_desc = phase
    epoch_start = time.perf_counter()
    n_batches = len(loader)
    use_tty = sys.stderr.isatty()
    plain_log_every = max(
        log_every_steps,
        max(1, min(_STEP_LOG_PLAIN_CAP, n_batches // _STEP_LOG_PLAIN_DIVISOR)),
    )
    with context:
        iterable = loader
        pbar = None
        if log and use_tty and n_batches > 0:
            iterable = tqdm(
                loader,
                total=n_batches,
                desc=tqdm_desc,
                mininterval=0.5,
                file=sys.stderr,
            )
            pbar = iterable
        prev_step_end = time.perf_counter()
        for batch_idx, batch in enumerate(iterable):
            batch_ready_t = time.perf_counter()
            profile_this_step = log and training and batch_idx < profile_steps

            def _sync_if_profile() -> None:
                if profile_this_step:
                    torch.cuda.synchronize(device)

            clip_tensor = batch["clip_tensor"]
            action_label_ids = batch["action_label_ids"]
            displacement = batch["displacement"]
            move_start_t = time.perf_counter()
            if clip_tensor.device.type != "cuda":
                clip_tensor = clip_tensor.to(device, non_blocking=True)
            if action_label_ids.device.type != "cuda":
                action_label_ids = action_label_ids.to(device, non_blocking=True)
            if displacement.device.type != "cuda":
                displacement = displacement.to(device, non_blocking=True)
            if training:
                clip_tensor = _spatial_augment(
                    clip_tensor,
                    camera_move_proba=camera_move_proba,
                    crop_proba=crop_proba,
                )
            clip_tensor = clip_tensor.float()
            action_label_ids = action_label_ids.long()
            displacement = displacement.float()
            _sync_if_profile()
            # no_sync covers forward and backward. The next optimizer step
            # averages the gradients accumulated since the previous step.
            take_step = training and (batch_idx + 1) % acc_grad_iter == 0
            sync_context = contextlib.nullcontext()
            if training and not take_step and isinstance(model, DistributedDataParallel):
                sync_context = model.no_sync()
            forward_start_t = time.perf_counter()
            with sync_context:
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    outputs = model(clip_tensor, inference=not training)
                    action_logits = outputs["action_logits"].reshape(-1, NUM_HEAD_CLASSES)
                    action_labels = action_label_ids.reshape(-1)
                    cls_loss = F.cross_entropy(
                        action_logits,
                        action_labels,
                        weight=action_class_weights,
                    )
                    displ_loss = F.mse_loss(outputs["displacement"], displacement)
                    loss = 1.5 * cls_loss + displ_loss
                _sync_if_profile()
                backward_start_t = time.perf_counter()
                if training:
                    if scaler is None:
                        loss.backward()
                    else:
                        scaler.scale(loss).backward()
                    if take_step:
                        if scaler is None:
                            optimizer.step()
                        else:
                            scaler.step(optimizer)
                            scaler.update()
                        optimizer.zero_grad()
                        scheduler.step()
            _sync_if_profile()
            backward_end_t = time.perf_counter()
            scalar_start_t = time.perf_counter()
            loss_value = float(loss.detach())
            cls_loss_value = float(cls_loss.detach())
            displ_loss_value = float(displ_loss.detach())
            scalar_end_t = time.perf_counter()
            total_loss += loss_value
            steps_done = batch_idx + 1
            running_loss = total_loss / steps_done
            lr_now = optimizer.param_groups[0]["lr"] if optimizer is not None else None
            log_start_t = time.perf_counter()
            if writer is not None and log:
                global_step = (epoch_index or 0) * n_batches + batch_idx
                writer.add_scalar(f"loss_step/{phase}", loss_value, global_step)
                writer.add_scalar(f"loss_step/{phase}_running", running_loss, global_step)
                writer.add_scalar(f"loss_step/{phase}_cls", cls_loss_value, global_step)
                writer.add_scalar(
                    f"loss_step/{phase}_displacement", displ_loss_value, global_step
                )
                if training and lr_now is not None:
                    writer.add_scalar("train/lr", lr_now, global_step)
            log_end_t = time.perf_counter()
            elapsed = time.perf_counter() - epoch_start
            avg_step_s = elapsed / steps_done
            epoch_eta_s = avg_step_s * (n_batches - steps_done)
            if profile_this_step:
                _print_profile(
                    epoch_index=epoch_index,
                    steps_done=steps_done,
                    n_batches=n_batches,
                    clip_tensor=clip_tensor,
                    batch=batch,
                    batch_ready_t=batch_ready_t,
                    prev_step_end=prev_step_end,
                    move_start_t=move_start_t,
                    forward_start_t=forward_start_t,
                    backward_start_t=backward_start_t,
                    backward_end_t=backward_end_t,
                    scalar_start_t=scalar_start_t,
                    scalar_end_t=scalar_end_t,
                    log_start_t=log_start_t,
                    log_end_t=log_end_t,
                )
            if log and pbar is not None:
                postfix = {
                    "loss": f"{loss_value:.4f}",
                    "run": f"{running_loss:.4f}",
                    "cls": f"{cls_loss_value:.4f}",
                    "disp": f"{displ_loss_value:.4f}",
                    "t": f"{avg_step_s:.2f}s",
                    "eta": _format_duration(epoch_eta_s),
                }
                if lr_now is not None:
                    postfix["lr"] = f"{lr_now:.1e}"
                pbar.set_postfix(postfix, refresh=False)
            elif log and n_batches > 0 and (
                steps_done % plain_log_every == 0 or steps_done == n_batches
            ):
                print(
                    _format_step_log(
                        phase=phase,
                        epoch_index=epoch_index,
                        nr_epochs=nr_epochs,
                        batch_idx=batch_idx,
                        num_batches=n_batches,
                        loss=loss_value,
                        running_loss=running_loss,
                        cls_loss=cls_loss_value,
                        displ_loss=displ_loss_value,
                        lr=lr_now,
                        avg_step_s=avg_step_s,
                        epoch_eta_s=epoch_eta_s,
                    ),
                    flush=True,
                )
            prev_step_end = time.perf_counter()
    return _mean_loss(total_loss, n_batches, device, world_size)


def _print_profile(**parts) -> None:
    batch = parts["batch"]
    log_end_t = parts["log_end_t"]
    batch_ready_t = parts["batch_ready_t"]
    total_profile_s = log_end_t - batch_ready_t
    data_profile = ""
    profile_count = float(batch.get("profile_count", torch.tensor(0.0)).sum().item())
    if profile_count:
        data_profile = (
            f" data_label_avg_s={float(batch['profile_label_s'].sum().item()) / profile_count:.4f}"
            f" data_read_avg_s={float(batch['profile_read_s'].sum().item()) / profile_count:.4f}"
            f" data_stack_avg_s={float(batch['profile_stack_s'].sum().item()) / profile_count:.4f}"
            f" data_move_avg_s={float(batch['profile_move_s'].sum().item()) / profile_count:.4f}"
            f" data_augment_avg_s={float(batch['profile_augment_s'].sum().item()) / profile_count:.4f}"
            f" data_total_avg_s={float(batch['profile_total_s'].sum().item()) / profile_count:.4f}"
            f" data_profile_items={profile_count:.0f}"
        )
    epoch_index = parts["epoch_index"]
    clip_tensor = parts["clip_tensor"]
    print(
        "train profile "
        f"epoch={epoch_index + 1 if epoch_index is not None else '?'} "
        f"step={parts['steps_done']}/{parts['n_batches']} "
        f"shape={tuple(clip_tensor.shape)} "
        f"dtype={clip_tensor.dtype} "
        f"device={clip_tensor.device} "
        f"data_wait_s={batch_ready_t - parts['prev_step_end']:.4f} "
        f"move_s={parts['forward_start_t'] - parts['move_start_t']:.4f} "
        f"forward_loss_s={parts['backward_start_t'] - parts['forward_start_t']:.4f} "
        f"scalar_sync_s={parts['scalar_end_t'] - parts['scalar_start_t']:.4f} "
        f"backward_optim_s={parts['backward_end_t'] - parts['backward_start_t']:.4f} "
        f"tb_log_s={log_end_t - parts['log_start_t']:.4f} "
        f"total_after_data_s={total_profile_s:.4f}"
        f"{data_profile}",
        flush=True,
    )


def _checkpoint_payload(
    *,
    kind: str,
    save_as: str,
    experiment_name: str,
    epoch: int,
    epochs_done: int,
    should_save: bool,
    train_loss: float,
    val_loss: float | None,
    epoch_map: float | None,
    epoch_per_class_map: dict[str, float] | None,
    epoch_challenge_map: float | None,
    best_map_metric: float,
    best_challenge_mAP: float,
    best_loss_metric: float,
    pretrained_checkpoint_path: str | None,
    config: TrainConfig,
    train_clips: list[VideoClip],
    val_clips: list[VideoClip],
    world_size: int,
    effective_batch: int,
    selection_metric: str | None = None,
    best_metric: float | None = None,
    checkpoint_path: str | None = None,
) -> dict:
    payload = {
        "checkpoint_kind": kind,
        "checkpoint_path": checkpoint_path or save_as,
        "experiment_name": experiment_name,
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_map_mine": epoch_map,
        "val_per_class_map_mine": epoch_per_class_map,
        "val_challenge_mAP": epoch_challenge_map,
        "pretrained_checkpoint_path": pretrained_checkpoint_path,
        "config": config.__dict__,
        "head_type": "action_only",
        "num_action_classes": NUM_ACTION_CLASSES,
        "num_background_classes": NUM_BACKGROUND_CLASSES,
        "num_train_clips": len(train_clips),
        "num_val_clips": len(val_clips),
        "run_validation": config.run_validation,
        "world_size": world_size,
        "effective_batch_size": effective_batch,
    }
    if kind == "epoch":
        payload["epoch_display"] = epochs_done
        payload["is_new_best"] = should_save
        payload["best_checkpoint_path"] = save_as
        payload["best_map_mine"] = best_map_metric
        payload["best_challenge_mAP"] = best_challenge_mAP
        payload["best_loss_metric"] = best_loss_metric
    else:
        payload["selection_metric"] = selection_metric
        payload["best_metric"] = best_metric
    return payload


def train_model_multi_gpu(
    clips: list[VideoClip],
    save_as: str,
    pretrained_checkpoint_path: str | None = None,
    experiment_name: str = "custom_tdeed",
    config: TrainConfig | None = None,
) -> str:
    config = config or TrainConfig()
    if str(config.device).startswith("cpu"):
        raise RuntimeError("custom-ballspotting-multi-gpu trains on CUDA GPUs.")
    rank, world_size, local_rank = _setup_process()
    device = "cuda"
    config.device = device
    run_log_dir = f"runs/{experiment_name}_{time.time()}"
    save_as, run_log_dir = _broadcast_run(save_as, run_log_dir, rank, world_size)
    log = rank == 0

    with _silence(not log):
        if config.run_validation:
            train_clips, val_clips = split_by_video(clips, config.train_split, config.random_seed)
        else:
            train_clips = clips
            val_clips = []

    # Same initialization on every rank. DDP then keeps the copies aligned.
    random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    model: torch.nn.Module = CustomTDeedModule(
        clip_len=config.clip_frames_count,
        num_actions=NUM_ACTION_CLASSES,
        n_layers=config.n_layers,
        sgp_ks=config.sgp_ks,
        sgp_k=config.sgp_k,
        features_model_name=config.features_model_name,
        temporal_shift_mode=config.temporal_shift_mode,
        gaussian_blur_ks=config.gaussian_blur_kernel_size,
    )
    if pretrained_checkpoint_path:
        model.load_backbone(pretrained_checkpoint_path)
    model.to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)

    random.seed(config.random_seed + rank)
    torch.manual_seed(config.random_seed + rank)
    torch.cuda.manual_seed_all(config.random_seed + rank)

    num_workers = max(0, int(config.num_workers))
    train_dataset = CustomTDeedDataset(
        train_clips,
        displacement_radius=config.displacement_radius,
        flip_proba=config.flip_proba,
        even_choice_proba=config.even_choice_proba,
        enforced_epoch_size=config.enforce_train_epoch_size,
        profile_items=min(config.train_profile_steps * config.train_batch_size, 16) if log else 0,
    )
    if world_size > 1 and len(train_dataset) // world_size < config.train_batch_size:
        if dist.is_initialized():
            dist.destroy_process_group()
        raise RuntimeError(
            f"Training set has {len(train_dataset)} clips, fewer than "
            f"{world_size} GPUs times batch size {config.train_batch_size}."
        )
    train_loader, train_sampler = _build_epoch_loader(
        train_dataset,
        batch_size=config.train_batch_size,
        num_workers=num_workers,
        rank=rank,
        world_size=world_size,
        shuffle=True,
        drop_last=True,
        seed=config.random_seed,
    )
    val_loader = None
    val_sampler = None
    if config.run_validation and val_clips:
        val_dataset = CustomTDeedDataset(
            val_clips,
            displacement_radius=config.displacement_radius,
            enforced_epoch_size=config.enforce_val_epoch_size,
        )
        # Shard validation when every GPU gets at least one batch. A smaller
        # validation set is scored in full on every GPU so the averaged loss
        # still matches and every rank hits the same collective.
        shard_val = world_size > 1 and len(val_dataset) // world_size >= config.val_batch_size
        val_loader, val_sampler = _build_epoch_loader(
            val_dataset,
            batch_size=config.val_batch_size,
            num_workers=num_workers,
            rank=rank,
            world_size=world_size if shard_val else 1,
            shuffle=False,
            drop_last=shard_val,
            seed=config.random_seed,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda")
    optimizer_steps_per_epoch = max(1, len(train_loader) // config.acc_grad_iter)
    warmup_steps = optimizer_steps_per_epoch * config.warm_up_epochs
    total_steps = max(1, (config.nr_epochs - config.warm_up_epochs) * optimizer_steps_per_epoch)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, total_iters=max(1, warmup_steps)),
            CosineAnnealingLR(optimizer, T_max=total_steps),
        ],
        milestones=[max(1, warmup_steps)],
    )
    writer = SummaryWriter(log_dir=run_log_dir) if log else None
    effective_batch = config.train_batch_size * world_size * config.acc_grad_iter
    if writer is not None:
        logged_config = dict(config.__dict__)
        logged_config["world_size"] = world_size
        logged_config["effective_batch_size"] = effective_batch
        writer.add_text("train/config", json.dumps(logged_config, indent=2, default=str), 0)

    epoch_summary_path = os.path.join(run_log_dir, "epoch_summary.log")
    action_class_weights = torch.tensor(
        [1.0] * NUM_BACKGROUND_CLASSES
        + [
            config.ce_foreground_scale * TRAINING_CE_RELATIVE_WEIGHTS[action]
            for action in Action
        ],
        dtype=torch.float32,
        device=device,
    )
    use_map = config.eval_metric == "map" and config.run_validation and val_loader is not None
    if log and config.eval_metric == "map" and not config.run_validation:
        print(
            "Warning: eval_metric='map' requires run_validation=True; falling back to 'loss'.",
            flush=True,
        )
        use_map = False

    best_loss_metric = float("inf")
    best_map_metric = 0.0
    best_challenge_mAP = 0.0
    if log:
        print(
            "Multi-GPU training started "
            f"world_size={world_size} per_gpu_batch={config.train_batch_size} "
            f"acc_grad_iter={config.acc_grad_iter} effective_batch={effective_batch} "
            f"num_workers_per_gpu={num_workers} "
            f"train_clips={len(train_clips)} val_clips={len(val_clips)} "
            f"train_steps_per_gpu={len(train_loader)} "
            f"val_steps_per_gpu={len(val_loader) if val_loader is not None else 0} "
            f"eval_metric={config.eval_metric} map_start_epoch={config.map_start_epoch} "
            f"epoch_summary={epoch_summary_path}",
            flush=True,
        )
        if world_size > 1 and config.acc_grad_iter > 1:
            print(
                f"{world_size} GPUs with acc_grad_iter={config.acc_grad_iter} apply each "
                f"optimizer step to {effective_batch} clips. Pass --acc_grad_iter 1 so each "
                f"step covers {config.train_batch_size * world_size} clips and the current "
                f"learning rate stays matched to that batch.",
                flush=True,
            )
        print(
            f"num_workers={num_workers} is started on every GPU "
            f"({num_workers * world_size} decode processes).",
            flush=True,
        )

    train_start = time.perf_counter()
    epoch_summary_log_file = None
    try:
        if log:
            os.makedirs(run_log_dir, exist_ok=True)
            epoch_summary_log_file = open(epoch_summary_path, "w", encoding="utf-8")
            epoch_summary_log_file.write(
                f"# training_started experiment={experiment_name} world_size={world_size} "
                f"effective_batch={effective_batch} "
                f"t={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
            )
            epoch_summary_log_file.flush()
        for epoch in range(config.nr_epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            if log:
                print(f"Epoch {epoch + 1}/{config.nr_epochs}", flush=True)
            train_wall_start = time.perf_counter()
            train_loss = _run_epoch(
                model,
                train_loader,
                device,
                action_class_weights,
                rank=rank,
                world_size=world_size,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                acc_grad_iter=config.acc_grad_iter,
                epoch_index=epoch,
                nr_epochs=config.nr_epochs,
                phase="train",
                writer=writer,
                log_every_steps=config.log_every_steps,
                profile_steps=config.train_profile_steps,
                camera_move_proba=config.camera_move_proba,
                crop_proba=config.crop_proba,
            )
            train_wall_s = time.perf_counter() - train_wall_start
            val_wall_s = 0.0
            if val_loader is not None:
                val_wall_start = time.perf_counter()
                val_loss = _run_epoch(
                    model,
                    val_loader,
                    device,
                    action_class_weights,
                    rank=rank,
                    world_size=world_size,
                    epoch_index=epoch,
                    nr_epochs=config.nr_epochs,
                    phase="val",
                    writer=writer,
                    log_every_steps=config.log_every_steps,
                )
                val_wall_s = time.perf_counter() - val_wall_start
            else:
                val_loss = float("nan")

            epoch_map: float | None = None
            epoch_per_class_map: dict[str, float] | None = None
            epoch_challenge_map: float | None = None
            val_map_wall_s: float | None = None
            if use_map and epoch >= config.map_start_epoch:
                if log:
                    print(
                        f"  Computing val metrics (map_mine"
                        f"{' + SoccerNet challenge' if config.val_run_soccernet_challenge_map else ''}) "
                        f"@{config.map_delta_frames}f on {len(val_clips)} val clips …",
                        flush=True,
                    )
                    model.eval()
                    map_wall_start = time.perf_counter()
                    metrics = val_map(
                        _raw_model(model),
                        val_clips,
                        device=device,
                        val_batch_size=config.val_batch_size,
                        delta_frames=config.map_delta_frames,
                        dudek_style_scoring=config.val_map_dudek_style_scoring,
                        use_snms=config.val_map_use_snms,
                        snms_class_window=config.val_map_snms_class_window,
                        snms_threshold=config.val_map_snms_threshold,
                        soccernet_path=config.soccernet_path,
                        run_soccernet_challenge_map=config.val_run_soccernet_challenge_map,
                        soccernet_challenge_metric=config.soccernet_challenge_metric,
                        num_workers=num_workers,
                    )
                    val_map_wall_s = time.perf_counter() - map_wall_start
                    epoch_map = metrics.map_mine
                    epoch_per_class_map = metrics.per_class_map
                    epoch_challenge_map = metrics.challenge_mAP
                    model.train()
                if world_size > 1:
                    dist.barrier()

            if log and writer is not None:
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("timing/train_wall_s", train_wall_s, epoch)
                if val_loader is not None:
                    writer.add_scalar("loss/val", val_loss, epoch)
                    writer.add_scalar("timing/val_wall_s", val_wall_s, epoch)
                if epoch_map is not None:
                    writer.add_scalar("val/map_mine", epoch_map, epoch)
                    writer.add_scalar("val/map_wall_s", val_map_wall_s, epoch)
                    if epoch_challenge_map is not None:
                        writer.add_scalar("val/challenge_mAP", epoch_challenge_map, epoch)
                    if epoch_per_class_map is not None:
                        _log_val_per_class_map(writer=writer, epoch=epoch, per_class=epoch_per_class_map)
                writer.flush()

            should_save = False
            if log:
                if use_map and epoch >= config.map_start_epoch and epoch_map is not None:
                    if epoch_challenge_map is not None:
                        should_save = epoch_challenge_map > best_challenge_mAP
                        if should_save:
                            best_challenge_mAP = epoch_challenge_map
                    else:
                        should_save = epoch_map > best_map_metric
                        if should_save:
                            best_map_metric = epoch_map
                elif not (use_map and epoch >= config.map_start_epoch):
                    criterion_loss = val_loss if val_loader is not None else train_loss
                    should_save = criterion_loss == criterion_loss and criterion_loss < best_loss_metric
                    if should_save:
                        best_loss_metric = criterion_loss

                if epoch_map is not None:
                    parts = [f"  map_mine={epoch_map:.6f}"]
                    if epoch_challenge_map is not None:
                        parts.append(f"challenge_mAP={epoch_challenge_map:.6f}")
                    if val_map_wall_s is not None:
                        parts.append(f"wall_s={val_map_wall_s:.2f}")
                    print(" ".join(parts), flush=True)
                    if epoch_per_class_map is not None:
                        _print_val_per_class_map(config.map_delta_frames, epoch_per_class_map)

                epochs_done = epoch + 1
                total_elapsed = time.perf_counter() - train_start
                avg_epoch_s = total_elapsed / epochs_done
                remaining_epochs = config.nr_epochs - epochs_done
                train_eta_s = avg_epoch_s * remaining_epochs
                lr_end = optimizer.param_groups[0]["lr"]
                summary_parts = [
                    f"Epoch summary epoch={epochs_done}/{config.nr_epochs}",
                    f"train_loss={train_loss:.6f}",
                    f"train_wall_s={train_wall_s:.2f}",
                    f"lr={lr_end:.6g}",
                    f"world_size={world_size}",
                ]
                if val_loader is not None:
                    summary_parts.append(f"val_loss={val_loss:.6f}")
                    summary_parts.append(f"val_wall_s={val_wall_s:.2f}")
                if epoch_map is not None:
                    summary_parts.append(f"map_mine={epoch_map:.6f}")
                if epoch_per_class_map is not None:
                    summary_parts.append(
                        "per_class_map_mine="
                        + json.dumps(epoch_per_class_map, sort_keys=True, separators=(",", ":"))
                    )
                if epoch_challenge_map is not None:
                    summary_parts.append(f"challenge_mAP={epoch_challenge_map:.6f}")
                if val_map_wall_s is not None:
                    summary_parts.append(f"val_map_wall_s={val_map_wall_s:.2f}")
                if use_map and epoch >= config.map_start_epoch:
                    summary_parts.append(f"best_map_mine={best_map_metric:.6f}")
                    if config.val_run_soccernet_challenge_map:
                        summary_parts.append(f"best_challenge_mAP={best_challenge_mAP:.6f}")
                else:
                    summary_parts.append(f"best_loss={best_loss_metric:.6f}")
                summary_parts.append(f"avg_epoch={_format_duration(avg_epoch_s)}")
                if remaining_epochs > 0:
                    summary_parts.append(f"train_eta={_format_duration(train_eta_s)}")
                if should_save:
                    summary_parts.append("★ best checkpoint saved")
                summary_line = " ".join(summary_parts)
                print(summary_line, flush=True)
                if epoch_summary_log_file is not None:
                    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime())
                    epoch_summary_log_file.write(ts + summary_line + "\n")
                    epoch_summary_log_file.flush()

                state = _raw_model(model).state_dict()
                common_save = dict(
                    save_as=save_as,
                    experiment_name=experiment_name,
                    epoch=epoch,
                    epochs_done=epochs_done,
                    should_save=should_save,
                    train_loss=train_loss,
                    val_loss=val_loss if val_loader is not None else None,
                    epoch_map=epoch_map,
                    epoch_per_class_map=epoch_per_class_map,
                    epoch_challenge_map=epoch_challenge_map,
                    best_map_metric=best_map_metric,
                    best_challenge_mAP=best_challenge_mAP,
                    best_loss_metric=best_loss_metric,
                    pretrained_checkpoint_path=pretrained_checkpoint_path,
                    config=config,
                    train_clips=train_clips,
                    val_clips=val_clips,
                    world_size=world_size,
                    effective_batch=effective_batch,
                )
                if config.save_epoch_checkpoints:
                    epochs_dir, meta_dir = epoch_checkpoint_dirs(save_as)
                    os.makedirs(epochs_dir, exist_ok=True)
                    os.makedirs(meta_dir, exist_ok=True)
                    epoch_ckpt_path = os.path.join(epochs_dir, f"epoch_{epochs_done:03d}.pt")
                    torch.save(state, epoch_ckpt_path)
                    write_checkpoint_metadata(
                        epoch_ckpt_path,
                        _checkpoint_payload(
                            kind="epoch",
                            checkpoint_path=epoch_ckpt_path,
                            **common_save,
                        ),
                        metadata_file=os.path.join(meta_dir, f"epoch_{epochs_done:03d}.metadata.json"),
                    )
                if should_save:
                    os.makedirs(os.path.dirname(os.path.abspath(save_as)) or ".", exist_ok=True)
                    torch.save(state, save_as)
                    if epoch_challenge_map is not None:
                        active_metric_name = "val_challenge_mAP"
                        active_best = best_challenge_mAP
                    elif use_map and epoch >= config.map_start_epoch:
                        active_metric_name = "val_map_mine"
                        active_best = best_map_metric
                    elif val_loader is not None:
                        active_metric_name = "val_loss"
                        active_best = best_loss_metric
                    else:
                        active_metric_name = "train_loss"
                        active_best = best_loss_metric
                    write_checkpoint_metadata(
                        save_as,
                        _checkpoint_payload(
                            kind="best",
                            selection_metric=active_metric_name,
                            best_metric=active_best,
                            **common_save,
                        ),
                    )
            if world_size > 1:
                dist.barrier()
    finally:
        if epoch_summary_log_file is not None:
            epoch_summary_log_file.close()
        if writer is not None:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    return save_as


def train_from_dataset_multi_gpu(
    save_as: str,
    dataset_root: str,
    pretrained_checkpoint_path: str | None = None,
    experiment_name: str = "custom_tdeed",
    config: TrainConfig | None = None,
) -> str:
    config = config or TrainConfig()
    records = load_dataset_records(dataset_root)
    clips = build_clips(
        records,
        clip_frames_count=config.clip_frames_count,
        overlap=config.overlap,
        accepted_gap=2,
    )
    if not clips:
        raise ValueError("No clips found. Run frame extraction before training.")
    return train_model_multi_gpu(
        clips,
        save_as=save_as,
        pretrained_checkpoint_path=pretrained_checkpoint_path,
        experiment_name=experiment_name,
        config=config,
    )
