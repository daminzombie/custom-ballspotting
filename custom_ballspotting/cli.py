import os
import sys

import click

from custom_ballspotting.config import (
    dataclass_from_dict,
    load_json_config,
    merge_values,
    resolve_config_path,
)
from custom_ballspotting.checkpoints import render_checkpoint_path
from custom_ballspotting.data import extract_dataset_frames, find_first_mp4, load_dataset_records
from custom_ballspotting.inference import infer_video as infer_video_fn, infer_video_param_names
from custom_ballspotting.training import TrainConfig, train_from_dataset


@click.group()
def cli():
    """Custom ball action spotting CLI."""


@cli.command("extract-frames")
@click.option("--config", "config_path", type=str, required=True)
@click.option("--stride", type=int, default=None)
@click.option("--frame_target_width", type=int, default=None)
@click.option("--frame_target_height", type=int, default=None)
@click.option("--radius_seconds", type=int, default=None)
@click.option("--save_all", type=bool, default=None)
@click.option(
    "--jobs",
    type=int,
    default=None,
    help="Videos to extract at once. Default is 1. More than one shares the disk and usually finishes slower.",
)
@click.option(
    "--write_workers",
    type=int,
    default=None,
    help="Resize and JPEG threads per video. Default is 8 for one video, otherwise cores divided across jobs.",
)
def extract_frames(
    config_path: str,
    stride: int | None,
    frame_target_width: int | None,
    frame_target_height: int | None,
    radius_seconds: int | None,
    save_all: bool | None,
    jobs: int | None,
    write_workers: int | None,
):
    values = merge_values(
        load_json_config(config_path),
        {
            "stride": stride,
            "frame_target_width": frame_target_width,
            "frame_target_height": frame_target_height,
            "radius_seconds": radius_seconds,
            "save_all": save_all,
            "jobs": jobs,
            "write_workers": write_workers,
        },
    )
    dataset_root = resolve_config_path(_required(values, "dataset_root"), config_path)
    extract_dataset_frames(
        load_dataset_records(dataset_root),
        stride=values.get("stride", 2),
        target_width=values.get("frame_target_width", 1280),
        target_height=values.get("frame_target_height", 720),
        radius_seconds=values.get("radius_seconds"),
        save_all=values.get("save_all", False),
        jobs=values.get("jobs"),
        write_workers=values.get("write_workers"),
    )


def _train_options(command):
    command = click.option("--config", "config_path", type=str, required=True)(command)
    command = click.option("--pretrained_checkpoint_path", type=str, default=None)(command)
    command = click.option("--save_as", type=str, default=None)(command)
    command = click.option("--experiment_name", type=str, default=None)(command)
    command = click.option("--clip_frames_count", type=int, default=None)(command)
    command = click.option("--overlap", type=int, default=None)(command)
    command = click.option("--displacement_radius", type=int, default=None)(command)
    command = click.option("--features_model_name", type=str, default=None)(command)
    command = click.option("--temporal_shift_mode", type=str, default=None)(command)
    command = click.option("--n_layers", type=int, default=None)(command)
    command = click.option("--sgp_ks", type=int, default=None)(command)
    command = click.option("--sgp_k", type=int, default=None)(command)
    command = click.option("--gaussian_blur_kernel_size", type=int, default=None)(command)
    command = click.option("--nr_epochs", type=int, default=None)(command)
    command = click.option("--warm_up_epochs", type=int, default=None)(command)
    command = click.option("--learning_rate", type=float, default=None)(command)
    command = click.option("--weight_decay", type=float, default=None)(command)
    command = click.option("--train_batch_size", type=int, default=None)(command)
    command = click.option("--val_batch_size", type=int, default=None)(command)
    command = click.option("--acc_grad_iter", type=int, default=None)(command)
    command = click.option("--flip_proba", type=float, default=None)(command)
    command = click.option("--camera_move_proba", type=float, default=None)(command)
    command = click.option("--crop_proba", type=float, default=None)(command)
    command = click.option("--even_choice_proba", type=float, default=None)(command)
    command = click.option("--train_split", type=float, default=None)(command)
    command = click.option("--enforce_train_epoch_size", type=int, default=None)(command)
    command = click.option("--enforce_val_epoch_size", type=int, default=None)(command)
    command = click.option("--log_every_steps", type=int, default=None)(command)
    command = click.option("--num_workers", type=int, default=None)(command)
    command = click.option("--train_profile_steps", type=int, default=None)(command)
    command = click.option("--random_seed", type=int, default=None)(command)
    command = click.option("--device", type=str, default=None)(command)
    command = click.option("--ce_foreground_scale", type=float, default=None)(command)
    command = click.option(
        "--run-validation/--no-run-validation",
        "run_validation",
        default=None,
        help="Use a train/val split and select best checkpoint by val loss; "
        "default off (matches dudek train-challenge). Omitted keeps JSON default.",
    )(command)
    return command


@cli.command("train")
@_train_options
def train(**kwargs):
    _run_train_command(require_pretrained=False, force_no_pretrained=False, **kwargs)


@cli.command("pretrain")
@_train_options
def pretrain(**kwargs):
    """Train from dataset_root without loading a pretrained checkpoint."""
    _run_train_command(require_pretrained=False, force_no_pretrained=True, **kwargs)


@cli.command("posttrain")
@_train_options
def posttrain(**kwargs):
    """Fine-tune from an existing T-DEED/custom-ballspotting checkpoint."""
    _run_train_command(require_pretrained=True, force_no_pretrained=False, **kwargs)


def _nproc_option(command):
    return click.option(
        "--nproc_per_node",
        type=int,
        default=None,
        help="Number of GPUs. Default: every visible CUDA device.",
    )(command)


@cli.group("multi-gpu")
def multi_gpu():
    """Train with one process per GPU and average the gradients.

    With more than one visible GPU this relaunches under torchrun. On 8 GPUs,
    pass --acc_grad_iter 1 so the effective batch stays train_batch_size times 8.
    """


@multi_gpu.command("train")
@_train_options
@_nproc_option
def multi_gpu_train(nproc_per_node: int | None, **kwargs):
    """Train from dataset_root on every visible GPU."""
    _run_multi_gpu_command(
        require_pretrained=False,
        force_no_pretrained=False,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


@multi_gpu.command("pretrain")
@_train_options
@_nproc_option
def multi_gpu_pretrain(nproc_per_node: int | None, **kwargs):
    """Train from dataset_root on every visible GPU, without a pretrained checkpoint."""
    _run_multi_gpu_command(
        require_pretrained=False,
        force_no_pretrained=True,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


@multi_gpu.command("posttrain")
@_train_options
@_nproc_option
def multi_gpu_posttrain(nproc_per_node: int | None, **kwargs):
    """Fine-tune an existing checkpoint on every visible GPU."""
    _run_multi_gpu_command(
        require_pretrained=True,
        force_no_pretrained=False,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


def _relaunch_multi_gpu(nproc_per_node: int | None) -> None:
    if os.environ.get("LOCAL_RANK") is not None:
        return
    import torch

    visible = torch.cuda.device_count()
    if visible < 1:
        raise click.ClickException("No CUDA device is visible.")
    nproc = visible if nproc_per_node is None else nproc_per_node
    if nproc < 1:
        raise click.ClickException("--nproc_per_node must be at least 1.")
    if nproc > visible:
        raise click.ClickException(
            f"--nproc_per_node {nproc} is larger than the {visible} visible CUDA devices."
        )
    if nproc == 1:
        return
    click.echo(f"Launching {nproc} GPU processes")
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(nproc),
            "--module",
            "custom_ballspotting.cli",
            *sys.argv[1:],
        ],
    )
    raise SystemExit(0)


def _run_multi_gpu_command(
    *,
    require_pretrained: bool,
    force_no_pretrained: bool,
    nproc_per_node: int | None,
    **kwargs,
) -> None:
    _relaunch_multi_gpu(nproc_per_node)
    from custom_ballspotting.training_multi_gpu import train_from_dataset_multi_gpu

    config_path = kwargs.pop("config_path")
    values = merge_values(load_json_config(config_path), kwargs)
    dataset_root = resolve_config_path(_required(values, "dataset_root"), config_path)
    experiment_name = values.get("experiment_name", "custom_tdeed")
    save_as_template = values.get("save_as")
    if save_as_template is not None:
        save_as_template = resolve_config_path(save_as_template, config_path)
    save_as = render_checkpoint_path(save_as_template, experiment_name=experiment_name)
    pretrained_checkpoint_path = None if force_no_pretrained else values.get("pretrained_checkpoint_path")
    if pretrained_checkpoint_path:
        pretrained_checkpoint_path = resolve_config_path(pretrained_checkpoint_path, config_path)
    if require_pretrained and not pretrained_checkpoint_path:
        raise click.ClickException("--pretrained_checkpoint_path is required for posttrain")
    config = dataclass_from_dict(TrainConfig, values)
    saved = train_from_dataset_multi_gpu(
        save_as=save_as,
        dataset_root=dataset_root,
        pretrained_checkpoint_path=pretrained_checkpoint_path,
        experiment_name=experiment_name,
        config=config,
    )
    if os.environ.get("RANK", "0") == "0":
        click.echo(f"Saved best checkpoint to {saved}")


def _run_train_command(require_pretrained: bool, force_no_pretrained: bool, **kwargs):
    config_path = kwargs.pop("config_path")
    config_values = load_json_config(config_path)
    values = merge_values(config_values, kwargs)
    dataset_root = resolve_config_path(_required(values, "dataset_root"), config_path)
    experiment_name = values.get("experiment_name", "custom_tdeed")
    save_as_template = values.get("save_as")
    if save_as_template is not None:
        save_as_template = resolve_config_path(save_as_template, config_path)
    save_as = render_checkpoint_path(save_as_template, experiment_name=experiment_name)
    pretrained_checkpoint_path = None if force_no_pretrained else values.get("pretrained_checkpoint_path")
    if pretrained_checkpoint_path:
        pretrained_checkpoint_path = resolve_config_path(pretrained_checkpoint_path, config_path)
    if require_pretrained and not pretrained_checkpoint_path:
        raise click.ClickException("--pretrained_checkpoint_path is required for posttrain")
    config = dataclass_from_dict(TrainConfig, values)
    train_from_dataset(
        save_as=save_as,
        dataset_root=dataset_root,
        pretrained_checkpoint_path=pretrained_checkpoint_path,
        experiment_name=experiment_name,
        config=config,
    )
    click.echo(f"Saved best checkpoint to {save_as}")


@cli.command("infer-video")
@click.option("--config", "config_path", type=str, default=None)
@click.option("--video_path", type=str, default=None, help="Video file for inference.")
@click.option(
    "--video_dir",
    type=str,
    default=None,
    help="Directory containing a single .mp4 (uses lexicographically first *.mp4).",
)
@click.option("--model_checkpoint_path", type=str, default=None)
@click.option("--output_path", type=str, default=None)
@click.option(
    "--frame_confidence_path",
    type=str,
    default=None,
    help="CSV table of per-frame confidence for every action. "
    "Defaults to a sibling of --output_path named *.frame_confidences.csv.",
)
@click.option(
    "--write-frame-confidences/--no-write-frame-confidences",
    "write_frame_confidences",
    default=None,
    help="Write the per-frame confidence CSV. Default writes it next to --output_path.",
)
@click.option("--clip_frames_count", type=int, default=None)
@click.option("--overlap", type=int, default=None)
@click.option("--stride", type=int, default=None)
@click.option("--frame_target_width", type=int, default=None)
@click.option("--frame_target_height", type=int, default=None)
@click.option("--features_model_name", type=str, default=None)
@click.option("--temporal_shift_mode", type=str, default=None)
@click.option("--n_layers", type=int, default=None)
@click.option("--sgp_ks", type=int, default=None)
@click.option("--sgp_k", type=int, default=None)
@click.option("--gaussian_blur_kernel_size", type=int, default=None)
@click.option("--val_batch_size", type=int, default=None)
@click.option("--inference_threshold", type=float, default=None)
@click.option(
    "--use-displacement-refinement/--no-use-displacement-refinement",
    "use_displacement_refinement",
    default=None,
)
@click.option("--displacement_max_frames", type=int, default=None)
@click.option("--extract_frames", type=bool, default=None)
@click.option("--device", type=str, default=None)
@click.option(
    "--num_workers",
    type=int,
    default=None,
    help="DataLoader worker processes for prefetching clips during inference. "
    "2 overlaps CPU data loading with GPU compute on multi-core machines. Default 0.",
)
@click.option(
    "--frame_write_workers",
    type=int,
    default=None,
    help="Threads for parallel frame resize+write during extraction. "
    "Default 8 saturates multi-core CPUs.",
)
def infer_video(config_path: str | None, **kwargs):
    values = merge_values(load_json_config(config_path), kwargs)
    video_dir = values.get("video_dir")
    video_path = values.get("video_path")
    if video_dir is not None:
        video_dir_resolved = resolve_config_path(video_dir, config_path)
        mp4 = find_first_mp4(video_dir_resolved)
        if mp4 is None:
            raise click.ClickException(f"No .mp4 file found in {video_dir_resolved}")
        values["video_path"] = mp4
    elif video_path is not None:
        values["video_path"] = resolve_config_path(video_path, config_path)
    else:
        raise click.ClickException("Provide --video_path or --video_dir")
    values.pop("video_dir", None)
    values["model_checkpoint_path"] = resolve_config_path(
        _required(values, "model_checkpoint_path"), config_path
    )
    values["output_path"] = resolve_config_path(
        values.get("output_path", "predictions.json"), config_path
    )
    frame_confidence_path = values.get("frame_confidence_path")
    if frame_confidence_path:
        values["frame_confidence_path"] = resolve_config_path(frame_confidence_path, config_path)
    infer_params = infer_video_param_names()
    filtered = {k: v for k, v in values.items() if k in infer_params}
    infer_video_fn(**filtered)


@cli.command("view")
@click.option("--config", "config_path", type=str, default=None)
@click.option("--predictions", "predictions_path", type=str, default=None)
@click.option("--port", type=int, default=8765)
def view(config_path: str | None, predictions_path: str | None, port: int):
    """Step through extracted frames with spotted actions on a frame timeline."""
    from pathlib import Path

    from custom_ballspotting.viewer import serve_predictions

    if predictions_path is None and config_path is not None:
        configured = load_json_config(config_path)
        predictions_path = configured.get("output_path")
        if not predictions_path:
            raise click.ClickException("Config has no output_path")
    if predictions_path is None:
        default = Path("predictions/sample_predictions_720p.json")
        if not default.is_file():
            raise click.ClickException("Provide --predictions or --config")
        predictions_path = str(default.resolve())
    else:
        predictions_path = resolve_config_path(predictions_path, config_path)
    if not Path(predictions_path).is_file():
        raise click.ClickException(f"Predictions file not found: {predictions_path}")
    serve_predictions(predictions_path, port=port)


def _required(values: dict, key: str):
    value = values.get(key)
    if value is None:
        raise click.ClickException(f"Missing required option: --{key}")
    return value


if __name__ == "__main__":
    cli()
