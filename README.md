# custom-ballspotting

`custom-ballspotting` is a reusable Python package for **ball action spotting** with custom labels. It uses a RegNet + temporal shift backbone, SGP-Mixer temporal stack, displacement loss, class weighting, frame/clip sampling, and video augmentations.

The model uses a single **action head**: background plus one logit per action class.

For the current **main** branch action set, `N = 20`, so the head has **`N + 1 = 21`** logits. The **`dudek`** branch uses the SoccerNet BAS vocabulary (12 actions) aligned with DUDEK’s `BASLabel`; check out that branch for dudek-matching label strings and SoccerNet tooling without editing `actions.py`.

## Package Design

The package is library-first and CLI-second:

```text
custom_ballspotting/
  actions.py       # custom action vocabulary, weights, thresholds, tolerances
  data.py          # dataset discovery (clip folders), frame extraction, clips, dataset
  training.py      # reusable training API
  inference.py     # reusable inference API
  cli.py           # thin command-line wrapper
  model/
    tdeed.py       # T-DEED model (action head + displacement)
    layers.py      # SGP-Mixer and temporal shift layers
    shift.py
```

You can use it from another Python project:

```python
from custom_ballspotting.training import TrainConfig, train_from_dataset
from custom_ballspotting.inference import infer_video
```

or from the terminal:

```bash
custom-ballspotting --help
```

## Install

From this directory:

```bash
uv pip install -e . --python ../dude.k/.venv/Scripts/python.exe
```

Or with a normal Python environment that has `pip`:

```bash
pip install -e .
```

After install:

```bash
custom-ballspotting --help
```

On this Windows workspace, if you are reusing the DUDEK venv, call:

```bash
../dude.k/.venv/Scripts/custom-ballspotting.exe --help
```

## Custom actions (main branch)

The action vocabulary is defined in `custom_ballspotting/actions.py` (broader than SoccerNet BAS). Dataset rows are interpreted as **action-only** annotations.

```python
class Action(str, Enum):
    PASS = "pass"
    PASS_RECEIVED = "pass_received"
    FREE_KICK = "free_kick"
    GOAL_KICK = "goal_kick"
    CORNER = "corner"
    THROW_IN = "throw_in"
    RECOVERY = "recovery"
    TACKLE = "tackle"
    INTERCEPTION = "interception"
    BALL_OUT_OF_PLAY_CLEAR = "ball_out_of_play_clear"
    BALL_OUT_OF_PLAY_DISTANT = "ball_out_of_play_distant"
    CLEARANCE = "clearance"
    TAKE_ON = "take_on"
    SUBSTITUTION = "substitution"
    BLOCK = "block"
    AERIAL_DUEL = "aerial_duel"
    SHOT = "shot"
    SAVE = "save"
    FOUL = "foul"
    GOAL = "goal"
```

Each class also has an `ActionConfig` for action-level metadata:

```python
ActionConfig(weight, min_score, tolerance_seconds)
```

`ActionConfig.weight` is used for inference/postprocessing scale-like metadata, while **training CE weights** live in `TRAINING_CE_RELATIVE_WEIGHTS`. Decode thresholds and NMS windows live in `custom_ballspotting/inference.py` (`DEFAULT_DECODE_THRESHOLDS`, `DEFAULT_DECODE_NMS_WINDOW_FRAMES`). Action CE uses the training weights.

## Dataset layout

Training uses clip folders under **`dataset_root`**. Set **`dataset_root`** in your JSON config files (`configs/*.json`); paths are resolved relative to the config file.

The loader walks **`dataset_root`** recursively for **`ground_truth.json`** or SoccerNet/dudek **`Labels-ball.json`**. Each folder that contains labels uses the lexicographically first **`*.mp4`** as the video. **`label`** strings in those files must match **`Action.value`** on this branch (e.g. **`pass`**, **`shot`**). Raw BAS strings such as **`"PASS"`** / **`"HIGH PASS"`** match the **`dudek`** branch’s `actions.py`, not **main**.

### `ground_truth.json` format

Files must contain an **`annotations`** array. Each element is one event:

| Field | Type | Meaning |
|---|---|---|
| **`label`** | string | Must match **`Action`** in `custom_ballspotting/actions.py` (e.g. **`pass`**, **`free_kick`**, **`shot`**). |
| **`position`** | integer | Time of the event in **milliseconds** from the start of that video file. |

Unknown **`label`** values are **skipped** (with one summary warning naming the unknown types).

Example:

```json
{
  "annotations": [
    { "label": "pass", "position": 14240 },
    { "label": "shot", "position": 250400 }
  ]
}
```

A top-level object with extra keys besides **`annotations`** is fine; unknown keys are unused. Rows whose **`label`** is not in **`Action`** are skipped.

Example folder layout:

```text
dataset_root/
  batch_or_game_id/
    56944/
      ground_truth.json
      <any_name>.mp4
```

## Frame Extraction

Frames must be extracted before training. The extractor saves frames next to each video under `.frames_<video_name>/`.

Using **`--config`** (required): paths such as **`dataset_root`** live in the JSON file:

```bash
custom-ballspotting extract-frames --config configs/extract_frames.example.json
```

Optional CLI flags override keys from the same config (`stride`, `frame_target_width`, etc.):

```bash
custom-ballspotting extract-frames \
  --config configs/extract_frames.example.json \
  --stride=2 \
  --frame_target_width=1280 \
  --frame_target_height=720 \
  --radius_seconds=8
```

For training, you usually do not need every frame. `radius_seconds=8` keeps frames around annotations plus stride frames, which is more storage-efficient for sparse action spotting. For inference on a full video, frames are extracted with `save_all=true` internally.

## Config Files

Commands **`extract-frames`**, **`train`**, **`pretrain`**, and **`posttrain`** take a **required** **`--config <json-file>`**. CLI flags on the same invocation override values from that JSON. **`multi-gpu train`**, **`multi-gpu pretrain`**, and **`multi-gpu posttrain`** take the same config and flags; see [Multi-GPU training](#multi-gpu-training).

**`infer-video`** may use **`--config`** alone or combine **`--video_path`** / **`--video_dir`** with **`--model_checkpoint_path`** (and other inference flags) without a config file.

Example configs live under `configs/`, including:

```text
extract_frames.example.json / extract_frames_720p.example.json / extract_frames_224.example.json
pretrain.example.json
posttrain_from_tdeed.example.json / posttrain_from_custom.example.json
posttrain_soccernet_challenge.example.json
final_posttrain_from_tdeed.example.json / final_posttrain_from_tdeed_720p.example.json
inference.example.json / inference_720p.example.json / inference_224.example.json
```

Training JSON needs only fields you want to override from **`TrainConfig`** (examples under `configs/` stay minimal). Defaults cover internal **`map_mine`** (**`val_map_*`**), **`soccernet_challenge_metric`** (**`at1`**), and **`val_run_soccernet_challenge_map`: `false`**. Add **`soccernet_path`** and **`val_run_soccernet_challenge_map`: `true`** when you want SoccerNet **`mAPevaluateTest`** during validation (install **`soccernet`**: `pip install 'custom-ballspotting[challenge]'`).

Training and frame-extraction configs must include **`dataset_root`** (root of the clip-folder tree). Inference configs use **`video_path`** or **`video_dir`** (directory whose first `*.mp4` is used).

Paths inside config files are resolved **relative to the config file’s directory** (`resolve_config_path` in `custom_ballspotting/config.py`).

### Training defaults (dudek-aligned)

By default, **`run_validation`** is **`true`**: clip folders under **`dataset_root`** are split by video using **`train_split`**, each epoch runs training and validation, and the best checkpoint is chosen by **`eval_metric`**. With **`eval_metric`: `"map"`** (default), **`map_mine`** is maximized for selection; if **`val_run_soccernet_challenge_map`** is **`true`** and SoccerNet challenge mAP runs successfully, **`challenge_mAP`** drives checkpoint selection. With **`eval_metric`: `"loss"`**, the best checkpoint uses lowest validation loss (`action_CE + displacement`). Use **`--no-run-validation`** only for final full-dataset retraining after you have already selected hyperparameters on a validation run.

Training logs: with an interactive TTY, **`tqdm`** shows loss, LR, and ETA on stderr; without a TTY (for example PM2), plain lines are printed at a throttled interval. **`epoch_summary.log`** under the TensorBoard run directory records one line per epoch. Increase **`log_every_steps`** if per-step plain logs are too noisy.

The default workflow extracts 720p frames:

```json
{
  "frame_target_width": 1280,
  "frame_target_height": 720
}
```

This matches your final dataset style: source videos are commonly 1280x720 or
1920x1080, and ball/contact detail can be too small after resizing to 224.

The default training clip settings are:

```json
{
  "clip_frames_count": 100,
  "overlap": 88
}
```

These are intentional: the T-DEED SoccerNetBall checkpoint was trained with
100-frame clips, and `overlap=88` increases the number of training samples.

The 720p tradeoff is large:

- much higher GPU memory,
- slower frame extraction,
- slower training/inference,
- larger extracted-frame folders.

The default configs therefore use small per-step batches and gradient accumulation:

```json
{
  "train_batch_size": 1,
  "val_batch_size": 1,
  "acc_grad_iter": 8
}
```

If your GPU runs out of memory at 720p, first try lowering
`train_batch_size`/`val_batch_size` to 1 if they are not already, then reduce
augmentation. Lowering `clip_frames_count` should be treated as a separate model
shape change because checkpoint compatibility is best with `clip_frames_count=100`.

## Chosen Training Strategy

For this project, the recommended first workflow is deliberately simple:

```text
T-DEED SoccerNetBall checkpoint
  -> long posttraining on the final custom product dataset
  -> final custom product checkpoint
```

We are **not** doing continued pretraining on old broadcast action-spotting classes for now, because those labels do not map cleanly to the final custom ball-action labels. Training on mismatched labels would require a separate temporary label schema/head and is intentionally out of the primary workflow.

So the main training command is:

```bash
custom-ballspotting posttrain --config configs/final_posttrain_from_tdeed.example.json
```

This is "posttraining" because it starts from an existing T-DEED checkpoint and adapts it to your final product dataset.

## Checkpoint Storage

All project checkpoints should live under the central repo folder:

```text
checkpoints/
```

The folder is local-only and ignored by `.gitignore`. It is not meant to be
committed to this repository. When a checkpoint is ready to share or deploy,
upload the selected `.pt` file and its `.metadata.json` sidecar to your
Hugging Face model repository.

Training configs use timestamped names by default:

```json
{
  "save_as": "../checkpoints/{experiment_name}_{timestamp}_best.pt"
}
```

At runtime this becomes a clear, unique path like:

```text
checkpoints/custom_final_product_posttrain_720p_20260428_073012_best.pt
```

For each saved best checkpoint, the trainer also writes a sidecar metadata file:

```text
checkpoints/custom_final_product_posttrain_720p_20260428_073012_best.metadata.json
```

The metadata records the experiment name, epoch, **`selection_metric`** (**`train_loss`**, **`val_loss`**, or mAP), **`best_metric`**, source checkpoint, training **`config`**, **`head_type`** (`"action_only"`), **`num_action_classes`**, and train/validation clip counts.

For inference, set `model_checkpoint_path` to the exact timestamped checkpoint
you want to evaluate. This is intentional: it avoids silently using the wrong
run when several experiments exist.

## Posttrain From T-DEED/SoccerNetBall

Use the T-DEED checkpoint as a backbone initializer and train a fresh action head on your final product dataset:

```bash
custom-ballspotting posttrain --config configs/final_posttrain_from_tdeed.example.json
```

Important: the architecture settings must match the checkpoint backbone:

```json
{
  "features_model_name": "regnety_002",
  "temporal_shift_mode": "gsf",
  "clip_frames_count": 100,
  "n_layers": 2,
  "sgp_ks": 9,
  "sgp_k": 4
}
```

If your `pretrained_checkpoint_path` is a standard SoccerNetBall T-DEED release, check its training config: many use **`rny008` / `regnety_008`**. `load_backbone()` requires **`features_model_name` to match** that checkpoint (same RegNet width). Use **`regnety_002`** only with a `rny002`/`regnety_002` trained weight file, or pretrain from ImageNet via timm without a T-DEED init.

The T-DEED checkpoint is loaded with `load_backbone()`, so only these parts are transferred:

```text
_features.*
_temp_fine.*
```

The custom prediction head is initialised fresh:

```text
action head: background + 20 actions
```

This is the recommended path when your custom dataset is small.

**Checkpoint migration:** weights from legacy two-head checkpoints (metadata **`head_type: "separate_action_team"`**) do **not** match the current module’s state dict. Use **`load_backbone()`** from an older release if you only need the backbone, or **retrain** with this package. The older single joint `2*N+1` head is likewise incompatible with **`load_all()`**; posttrain from a T-DEED/SoccerNetBall backbone as below.

The bundled `final_posttrain_from_tdeed*.json` examples run longer than a smoke test (`nr_epochs`: 30). Augmentation defaults match dudek **`train-challenge`** (`flip` / camera / crop at **0.1**, **`even_choice_proba`**: **0**). Raise **`even_choice_proba`** (for example toward **0.25**) if the dataset is tiny and labels are sparse. Those configs use **`train_batch_size`** / **`val_batch_size`** `1` and **`acc_grad_iter`** `8` so effective batch size stays reasonable on typical GPUs; adjust those fields if you need different memory usage.

## Optional Second-Stage Fine-Tuning

Do not run the same dataset twice with the same settings. That is just more epochs.

If you later want a second stage on the same final product dataset, make it intentionally different, for example:

- lower `learning_rate`,
- fewer augmentations,
- smaller enforced epoch sizes for quick iteration,
- a future `head-only` or `freeze_backbone` mode.

At the moment, the package trains the full model during posttraining. It does not yet expose a head-only freeze mode.

## Memory-Efficient Training

For smaller GPUs, lower batch size and use gradient accumulation:

```json
{
  "train_batch_size": 1,
  "val_batch_size": 1,
  "acc_grad_iter": 8
}
```

This keeps the effective batch size similar while reducing GPU memory.

## Multi-GPU training

`multi-gpu` runs one process per visible GPU and averages the gradients. The single-GPU commands above are unchanged. Checkpoints are the same action-only files.

On an 8-GPU machine, post-train with the existing config and set **`--acc_grad_iter 1`**:

```bash
custom-ballspotting multi-gpu posttrain \
  --config configs/posttrain_from_custom.example.json \
  --acc_grad_iter 1
```

`train` and `pretrain` are the same group:

```bash
custom-ballspotting multi-gpu train --config configs/pretrain.example.json
custom-ballspotting multi-gpu pretrain --config configs/pretrain.example.json
```

The effective batch is **`train_batch_size * gpu_count * acc_grad_iter`**. The example configs use batch **1** and **`acc_grad_iter` 8**, which is an effective batch of 8 on one GPU. On 8 GPUs, **`--acc_grad_iter 1`** keeps that effective batch of 8, so the learning rate in the config still applies. Leaving **`acc_grad_iter`** at 8 on 8 GPUs makes each optimizer step cover 64 clips.

With more than one GPU the command relaunches itself under `torchrun`. **`--nproc_per_node`** uses fewer devices than are visible:

```bash
custom-ballspotting multi-gpu posttrain \
  --config configs/posttrain_from_custom.example.json \
  --acc_grad_iter 1 \
  --nproc_per_node 4
```

**`num_workers`** is the DataLoader process count on each GPU. A config value of 4 on 8 GPUs starts 32 decode processes. Validation loss is split across the GPUs. The mAP pass at the end of an epoch still runs on one GPU.

For quick smoke tests:

```json
{
  "nr_epochs": 2,
  "enforce_train_epoch_size": 500,
  "enforce_val_epoch_size": 100
}
```

## Inference

When you train with this package, the best **`*.pt`** file is saved next to **`*.metadata.json`**. Inference loads that metadata and, for any argument you **omit**, uses the **same training `TrainConfig`** (clip length, overlap, backbone name, temporal head, batch size, blur setting, etc.) so the rebuilt model matches the checkpoint. Passing flags or JSON overrides still wins (**explicit overrides metadata**).

If **`metadata`** is missing (for example an exported weight file only), a warning is logged and built-in defaults are used; supply **`clip_frames_count`**, **`overlap`**, **`frame_targets`**, and architecture flags yourself so they match how the model was trained.

Training saves **`num_action_classes`** in metadata. If it does not match the current **`actions.py`**, inference raises a clear error (label order and logits would be wrong).

From a posttrained checkpoint:

```bash
custom-ballspotting infer-video --config configs/inference.example.json
```

Minimal direct invocation (architecture read from **`../checkpoints/your_run_best.metadata.json`** if present):

```bash
custom-ballspotting infer-video \
  --video_path="../data/videos/sample.mp4" \
  --model_checkpoint_path="../checkpoints/your_run_best.pt" \
  --output_path="../predictions/sample_predictions.json"
```

For a 720p-trained checkpoint:

```bash
custom-ballspotting infer-video --config configs/inference_720p.example.json
```

Or direct (either **`--video_path`** to one file or **`--video_dir`** to a folder containing an `.mp4`; the first match is used lexicographically):

```bash
custom-ballspotting infer-video \
  --video_path="../data/videos/sample.mp4" \
  --model_checkpoint_path="../checkpoints/custom_final_product_posttrain_720p_YYYYMMDD_HHMMSS_best.pt" \
  --output_path="../predictions/sample_predictions.json" \
  --clip_frames_count=100 \
  --overlap=88 \
  --stride=2 \
  --frame_target_width=1280 \
  --frame_target_height=720 \
  --inference_threshold=0.2
```

Input video resolution can be 1920x1080 or any normal video size. Frames are resized to the configured target size before inference.
For a model trained with 720p extracted frames, **`infer_video`** aligns resolution and tiling with training automatically when **`metadata`** is present; you can still set
`frame_target_width`, `frame_target_height`, `clip_frames_count`, and `overlap` explicitly when needed.

Output format:

```json
{
  "video_path": "videos/sample.mp4",
  "fps": 25.0,
  "predictions": [
    {
      "label": "pass",
      "position": 14240,
      "gameTime": "1 - 00:14",
      "confidence": 0.78
    }
  ]
}
```

Each prediction is **action-only**: **`confidence`** is the softmax probability for that class at the decoded frame (after temporal fusion, peak finding, displacement refinement, and per-class NMS).

The same run also writes the confidence of **every action on every scored frame** as a CSV table (stride gaps and padded tail frames are omitted). By default that file sits next to `--output_path` as `*.frame_confidences.csv`, with the same table as `*.frame_confidences.xlsx`. Set **`frame_confidence_path`** to choose the path, or **`--no-write-frame-confidences`** to skip it. Open the `.xlsx` in a spreadsheet: one row is one frame, and `frame`, `position_ms`, and that action's cell are filled yellow. In the CSV those same three cells are wrapped in `[...]`.

```csv
frame,position_ms,spotted_action,background,pass,shot
0,0,,0.98,0.02,0.0
2,80,pass,0.88,0.11,0.01
4,160,,0.19,0.78,0.03
```

`spotted_action` is the decoded action name when a prediction lands on that frame, and blank otherwise. `background` is the action-head background probability. Each other column is one action's confidence, the value used for peak picking. `position_ms` matches prediction `position`. The snippet above shows `pass` and `shot`; the file includes every action.

## Python API

Training from another project:

```python
from custom_ballspotting.training import TrainConfig, train_from_dataset

config = TrainConfig(
    clip_frames_count=100,
    overlap=88,
    nr_epochs=10,
    train_batch_size=1,
    val_batch_size=1,
    acc_grad_iter=8,
)

train_from_dataset(
    save_as="checkpoints/{experiment_name}_{timestamp}_best.pt",
    dataset_root="data/custom/dataset",
    pretrained_checkpoint_path="checkpoints/tdeed_checkpoint_best.pt",
    experiment_name="my_custom_posttrain",
    config=config,
)
```

Inference from another project:

```python
from custom_ballspotting.inference import infer_video

result = infer_video(
    video_path="videos/sample.mp4",
    model_checkpoint_path="checkpoints/my_custom_posttrain_YYYYMMDD_HHMMSS_best.pt",
    output_path="predictions/sample.json",
)
```

Optional kwargs (for example **`clip_frames_count`**) override **`*.metadata.json`** when set; **`None`/omitted** uses metadata then defaults.

```python
result = infer_video(
    video_path="videos/sample.mp4",
    model_checkpoint_path="checkpoints/run_best.pt",
    output_path="predictions/sample.json",
    inference_threshold=0.25,
)
```

Using lower-level APIs:

```python
from custom_ballspotting.data import load_dataset_records, build_clips
from custom_ballspotting.training import train_model, TrainConfig

records = load_dataset_records("data/custom/dataset")
clips = build_clips(records, clip_frames_count=100, overlap=88)
train_model(
    clips,
    save_as="checkpoints/{experiment_name}_{timestamp}_best.pt",
    config=TrainConfig(nr_epochs=5),
)
```

## Recommended Workflow

1. Define or update `custom_ballspotting/actions.py`.
2. Arrange clip folders under **`dataset_root`**: each clip directory contains **`ground_truth.json`** and one **`*.mp4`** (see [Dataset layout](#dataset-layout)).
3. Extract frames (`extract-frames --config …` with **`dataset_root`** in the JSON).
4. Posttrain from a strong T-DEED/SoccerNetBall checkpoint (`posttrain --config …`). On several GPUs use `multi-gpu posttrain` with `--acc_grad_iter 1` ([Multi-GPU training](#multi-gpu-training)).
5. Run inference on sample videos (`infer-video` with **`--config`** or **`--video_path`** / **`--video_dir`**).
6. Review false positives/negatives and adjust:
   - annotation quality,
   - `DEFAULT_DECODE_THRESHOLDS`,
   - `DEFAULT_DECODE_NMS_WINDOW_FRAMES`,
   - action CE weights,
   - augmentation settings.

For your current situation, start with:

```bash
custom-ballspotting extract-frames --config configs/extract_frames.example.json
custom-ballspotting posttrain --config configs/final_posttrain_from_tdeed.example.json
custom-ballspotting infer-video --config configs/inference.example.json
```

Equivalent explicit 720p aliases are also available:

```bash
custom-ballspotting extract-frames --config configs/extract_frames_720p.example.json
custom-ballspotting posttrain --config configs/final_posttrain_from_tdeed_720p.example.json
custom-ballspotting infer-video --config configs/inference_720p.example.json
```
