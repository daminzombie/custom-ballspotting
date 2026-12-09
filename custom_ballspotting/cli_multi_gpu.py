"""CLI for one-process-per-GPU training.

The single-GPU commands in ``custom_ballspotting.cli`` are unchanged.
This entry point relaunches itself under ``torchrun`` when more than one
CUDA device is visible.
"""

from __future__ import annotations

import os
import sys

import click
import torch

from custom_ballspotting.checkpoints import render_checkpoint_path
from custom_ballspotting.cli import _required, _train_options
from custom_ballspotting.config import dataclass_from_dict, load_json_config, merge_values, resolve_config_path
from custom_ballspotting.training import TrainConfig
from custom_ballspotting.training_multi_gpu import train_from_dataset_multi_gpu


@click.group()
def cli():
    """Train on every visible GPU. One process per GPU, gradients averaged.

    With more than one GPU this relaunches under torchrun. Pass
    --nproc_per_node to use fewer devices than are visible. On 8 GPUs, add
    --acc_grad_iter 1 so the effective batch stays train_batch_size * 8.
    """


def _relaunch_if_needed(nproc_per_node: int | None) -> None:
    if os.environ.get("LOCAL_RANK") is not None:
        return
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
            "custom_ballspotting.cli_multi_gpu",
            *sys.argv[1:],
        ],
    )
    raise SystemExit(0)


def _run_train_command(
    *,
    require_pretrained: bool,
    force_no_pretrained: bool,
    nproc_per_node: int | None,
    **kwargs,
) -> None:
    _relaunch_if_needed(nproc_per_node)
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


@cli.command("train")
@_train_options
@click.option(
    "--nproc_per_node",
    type=int,
    default=None,
    help="Number of GPUs. Default: every visible CUDA device.",
)
def train(nproc_per_node: int | None, **kwargs):
    """Train from dataset_root. Loads a checkpoint only when the config sets one."""
    _run_train_command(
        require_pretrained=False,
        force_no_pretrained=False,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


@cli.command("pretrain")
@_train_options
@click.option(
    "--nproc_per_node",
    type=int,
    default=None,
    help="Number of GPUs. Default: every visible CUDA device.",
)
def pretrain(nproc_per_node: int | None, **kwargs):
    """Train from dataset_root without loading a pretrained checkpoint."""
    _run_train_command(
        require_pretrained=False,
        force_no_pretrained=True,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


@cli.command("posttrain")
@_train_options
@click.option(
    "--nproc_per_node",
    type=int,
    default=None,
    help="Number of GPUs. Default: every visible CUDA device.",
)
def posttrain(nproc_per_node: int | None, **kwargs):
    """Fine-tune from an existing T-DEED or custom-ballspotting checkpoint."""
    _run_train_command(
        require_pretrained=True,
        force_no_pretrained=False,
        nproc_per_node=nproc_per_node,
        **kwargs,
    )


if __name__ == "__main__":
    cli()
