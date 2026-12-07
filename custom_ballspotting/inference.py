import csv
import inspect
import json
import logging
import math
import os
import sys
import zipfile
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from custom_ballspotting.actions import (
    Action,
    NUM_ACTION_CLASSES,
    NUM_TEAM_ACTION_CLASSES,
)
from custom_ballspotting.checkpoints import read_checkpoint_metadata
from custom_ballspotting.data import (
    CustomTDeedDataset,
    VideoRecord,
)
from custom_ballspotting.model.tdeed import CustomTDeedModule, team_action_probabilities

_logger = logging.getLogger(__name__)


DEFAULT_DECODE_THRESHOLDS: dict[str, float] = {
    Action.PASS.value: 0.20,
    Action.PASS_RECEIVED.value: 0.20,
    Action.FREE_KICK.value: 0.25,
    Action.GOAL_KICK.value: 0.25,
    Action.CORNER.value: 0.25,
    Action.THROW_IN.value: 0.25,
    Action.RECOVERY.value: 0.25,
    Action.TACKLE.value: 0.30,
    Action.INTERCEPTION.value: 0.40,
    Action.BALL_OUT_OF_PLAY.value: 0.45,
    Action.CLEARANCE.value: 0.40,
    Action.TAKE_ON.value: 0.40,
    Action.SUBSTITUTION.value: 0.50,
    Action.BLOCK.value: 0.45,
    Action.AERIAL_DUEL.value: 0.40,
    Action.SHOT.value: 0.40,
    Action.SAVE.value: 0.45,
    Action.FOUL.value: 0.50,
    Action.GOAL.value: 0.50,
}

DEFAULT_DECODE_NMS_WINDOW_FRAMES: dict[str, int] = {
    # These are duplicate-decoding windows, not evaluator match tolerances.
    # Keep fast ball actions small so genuine quick sequences can survive.
    Action.PASS.value: 4,
    Action.PASS_RECEIVED.value: 4,
    Action.FREE_KICK.value: 8,
    Action.GOAL_KICK.value: 8,
    Action.CORNER.value: 8,
    Action.THROW_IN.value: 8,
    Action.RECOVERY.value: 8,
    Action.TACKLE.value: 8,
    Action.INTERCEPTION.value: 6,
    Action.BALL_OUT_OF_PLAY.value: 12,
    Action.CLEARANCE.value: 8,
    Action.TAKE_ON.value: 8,
    Action.SUBSTITUTION.value: 40,
    Action.BLOCK.value: 8,
    Action.AERIAL_DUEL.value: 6,
    Action.SHOT.value: 8,
    Action.SAVE.value: 8,
    Action.FOUL.value: 12,
    Action.GOAL.value: 12,
}


def _coerce_infer_param(
    name: str,
    explicit: object,
    train_cfg: dict | None,
    fallback: object,
) -> object:
    if explicit is not None:
        return explicit
    if train_cfg and name in train_cfg and train_cfg[name] is not None:
        return train_cfg[name]
    return fallback


def resolve_infer_video_params(
    model_checkpoint_path: str,
    *,
    clip_frames_count: int | None = None,
    overlap: int | None = None,
    stride: int | None = None,
    frame_target_width: int | None = None,
    frame_target_height: int | None = None,
    features_model_name: str | None = None,
    temporal_shift_mode: str | None = None,
    n_layers: int | None = None,
    sgp_ks: int | None = None,
    sgp_k: int | None = None,
    gaussian_blur_kernel_size: int | None = None,
    val_batch_size: int | None = None,
    inference_threshold: float | None = None,
    decode_thresholds: dict[str, float] | None = None,
    decode_nms_window_frames: dict[str, int] | None = None,
    use_displacement_refinement: bool | None = None,
    displacement_max_frames: int | None = None,
    extract_frames: bool | None = None,
    device: str | None = None,
) -> dict:
    """
    Merge explicit args with ``*.metadata.json`` from training (if present),
    then package defaults. Used by :func:`infer_video` so the model matches
    the trained architecture and clip geometry.
    """
    meta = read_checkpoint_metadata(model_checkpoint_path)
    if meta is not None:
        n_saved = meta.get("num_action_classes")
        if n_saved is not None and int(n_saved) != NUM_ACTION_CLASSES:
            raise ValueError(
                f"Checkpoint expects num_action_classes={n_saved} (see metadata), "
                f"but this install has NUM_ACTION_CLASSES={NUM_ACTION_CLASSES}. "
                "Use a checkpoint trained with the same Action enum / actions.py, or "
                "align the code with the checkpoint."
            )
        n_team_saved = meta.get("num_team_action_classes")
        if n_team_saved is not None and int(n_team_saved) != NUM_TEAM_ACTION_CLASSES:
            raise ValueError(
                f"Checkpoint expects num_team_action_classes={n_team_saved} (see metadata), "
                f"but this install has NUM_TEAM_ACTION_CLASSES={NUM_TEAM_ACTION_CLASSES}. "
                "Use a checkpoint trained with the same Action enum / actions.py."
            )
        head_type = meta.get("head_type")
        if head_type is not None and head_type != "separate_action_team":
            raise ValueError(
                f"Checkpoint head_type={head_type!r} is not compatible with the "
                "separate action/team model head. Retrain custom-ballspotting or "
                "use a matching checkpoint."
            )
    else:
        _logger.warning(
            "No sibling .metadata.json for checkpoint %s; using only explicit args "
            "and defaults. Prefer checkpoints saved by this package next to *.metadata.json "
            "so clip and model architecture match training.",
            model_checkpoint_path,
        )

    train_cfg = (meta or {}).get("config") if isinstance((meta or {}).get("config"), dict) else None

    device_resolved = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    extract_resolved = True if extract_frames is None else extract_frames
    threshold_resolved = 0.2 if inference_threshold is None else inference_threshold
    thresholds_resolved = dict(DEFAULT_DECODE_THRESHOLDS)
    thresholds_resolved.update(decode_thresholds or {})
    nms_windows_resolved = dict(DEFAULT_DECODE_NMS_WINDOW_FRAMES)
    nms_windows_resolved.update(decode_nms_window_frames or {})
    use_displacement_resolved = (
        True if use_displacement_refinement is None else use_displacement_refinement
    )
    displacement_max_resolved = 4 if displacement_max_frames is None else displacement_max_frames

    return {
        "clip_frames_count": int(
            _coerce_infer_param("clip_frames_count", clip_frames_count, train_cfg, 100)
        ),
        "overlap": int(_coerce_infer_param("overlap", overlap, train_cfg, 88)),
        "stride": int(_coerce_infer_param("stride", stride, train_cfg, 2)),
        "frame_target_width": int(
            _coerce_infer_param("frame_target_width", frame_target_width, train_cfg, 1280)
        ),
        "frame_target_height": int(
            _coerce_infer_param("frame_target_height", frame_target_height, train_cfg, 720)
        ),
        "features_model_name": str(
            _coerce_infer_param(
                "features_model_name", features_model_name, train_cfg, "regnety_002"
            )
        ),
        "temporal_shift_mode": str(
            _coerce_infer_param("temporal_shift_mode", temporal_shift_mode, train_cfg, "gsf")
        ),
        "n_layers": int(_coerce_infer_param("n_layers", n_layers, train_cfg, 2)),
        "sgp_ks": int(_coerce_infer_param("sgp_ks", sgp_ks, train_cfg, 9)),
        "sgp_k": int(_coerce_infer_param("sgp_k", sgp_k, train_cfg, 4)),
        "gaussian_blur_kernel_size": int(
            _coerce_infer_param(
                "gaussian_blur_kernel_size", gaussian_blur_kernel_size, train_cfg, 5
            )
        ),
        "val_batch_size": int(_coerce_infer_param("val_batch_size", val_batch_size, train_cfg, 1)),
        "inference_threshold": float(threshold_resolved),
        "decode_thresholds": {str(k): float(v) for k, v in thresholds_resolved.items()},
        "decode_nms_window_frames": {str(k): int(v) for k, v in nms_windows_resolved.items()},
        "use_displacement_refinement": bool(use_displacement_resolved),
        "displacement_max_frames": int(displacement_max_resolved),
        "extract_frames": bool(extract_resolved),
        "device": device_resolved,
    }


def infer_video(
    video_path: str,
    model_checkpoint_path: str,
    output_path: str | None = None,
    clip_frames_count: int | None = None,
    overlap: int | None = None,
    stride: int | None = None,
    frame_target_width: int | None = None,
    frame_target_height: int | None = None,
    features_model_name: str | None = None,
    temporal_shift_mode: str | None = None,
    n_layers: int | None = None,
    sgp_ks: int | None = None,
    sgp_k: int | None = None,
    gaussian_blur_kernel_size: int | None = None,
    val_batch_size: int | None = None,
    inference_threshold: float | None = None,
    decode_thresholds: dict[str, float] | None = None,
    decode_nms_window_frames: dict[str, int] | None = None,
    use_displacement_refinement: bool | None = None,
    displacement_max_frames: int | None = None,
    extract_frames: bool | None = None,
    device: str | None = None,
    model: "CustomTDeedModule | None" = None,
    num_workers: int = 0,
    frame_write_workers: int = 8,
    frame_confidence_path: str | None = None,
    write_frame_confidences: bool | None = None,
) -> dict:
    """Run ball-action spotting inference on a video and return predictions.

    Every extracted frame is fused into dense per-frame logits: clipping uses sliding
    windows, and overlaps are averaged in :func:`score_video`. Larger ``val_batch_size``
    only batches clips for throughput and does **not** drop frames.

    Videos shorter than one temporal clip (``clip_frames_count``) are padded for the model;
    padded tail timesteps are ignored when accumulating scores.

    Parameters
    ----------
    output_path:
        If provided, write the result JSON to this path. If ``None`` (default),
        skip the file write and only return the dict. Useful for API servers.
    frame_confidence_path:
        Where to write the per-frame confidence table (CSV, one row per frame).
        When omitted and ``output_path`` is set, a sibling ``*.frame_confidences.csv``
        is used. A ``.json`` suffix is rewritten to ``.csv``.
    write_frame_confidences:
        Set ``False`` to skip that file. ``None`` writes it whenever a destination
        path is available (explicit ``frame_confidence_path`` or ``output_path``).
    model:
        A pre-loaded, warmed-up ``CustomTDeedModule`` already on the target device.
        When given, model loading is skipped entirely — essential for hot-model
        servers where one GPU process handles many requests. When ``None`` (default),
        the model is loaded from ``model_checkpoint_path`` as before.
    num_workers:
        Number of DataLoader worker processes for prefetching clips while the GPU
        runs the current batch. On a single-GPU multi-CPU machine, ``2`` overlaps
        data loading with GPU compute. Default ``0`` is safe and uses the
        per-clip ``ThreadPoolExecutor`` inside ``TDeedClip.from_clip`` instead.
    frame_write_workers:
        Number of threads for parallel frame resize+write during extraction.
        OpenCV C-level calls release the GIL so threads give real CPU parallelism.
        Default ``8`` saturates typical multi-core CPUs without spawning too many
        threads.
    """
    p = resolve_infer_video_params(
        model_checkpoint_path,
        clip_frames_count=clip_frames_count,
        overlap=overlap,
        stride=stride,
        frame_target_width=frame_target_width,
        frame_target_height=frame_target_height,
        features_model_name=features_model_name,
        temporal_shift_mode=temporal_shift_mode,
        n_layers=n_layers,
        sgp_ks=sgp_ks,
        sgp_k=sgp_k,
        gaussian_blur_kernel_size=gaussian_blur_kernel_size,
        val_batch_size=val_batch_size,
        inference_threshold=inference_threshold,
        decode_thresholds=decode_thresholds,
        decode_nms_window_frames=decode_nms_window_frames,
        use_displacement_refinement=use_displacement_refinement,
        displacement_max_frames=displacement_max_frames,
        extract_frames=extract_frames,
        device=device,
    )

    video = VideoRecord(video_path=os.path.abspath(video_path), annotations=[])
    if p["extract_frames"] or not os.path.exists(video.frames_path):
        video.extract_frames(
            stride=p["stride"],
            target_width=p["frame_target_width"],
            target_height=p["frame_target_height"],
            save_all=True,
            write_workers=frame_write_workers,
        )
    clips = []
    clip_len = int(p["clip_frames_count"])
    overlap_frames = int(p["overlap"])
    for continuous_clip in video.get_clips(accepted_gap=p["stride"]):
        clips.extend(continuous_clip.split(clip_len, overlap_frames, pad_if_shorter=True))
    if not clips:
        raise ValueError(
            "No inference clips could be formed (video may have produced zero decoded frames)."
        )
    dataset = CustomTDeedDataset(clips, displacement_radius=0)
    loader = DataLoader(
        dataset,
        batch_size=p["val_batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=p["device"] == "cuda" and num_workers > 0,
    )

    if model is None:
        model = CustomTDeedModule(
            clip_len=p["clip_frames_count"],
            num_actions=NUM_ACTION_CLASSES,
            n_layers=p["n_layers"],
            sgp_ks=p["sgp_ks"],
            sgp_k=p["sgp_k"],
            features_model_name=p["features_model_name"],
            temporal_shift_mode=p["temporal_shift_mode"],
            gaussian_blur_ks=p["gaussian_blur_kernel_size"],
        )
        model.load_all(model_checkpoint_path)
        model.to(p["device"])
        model.eval()

    scores, displacements, action_scores, team_scores = score_video(
        model,
        clips,
        loader,
        device=p["device"],
        return_displacements=True,
        return_components=True,
    )
    fps_infer = float(video.metadata_fps)
    if not math.isfinite(fps_infer) or fps_infer <= 0:
        fps_infer = 25.0
    predictions = scores_to_predictions(
        scores,
        fps=fps_infer,
        threshold=p["inference_threshold"],
        decode_thresholds=p["decode_thresholds"],
        decode_nms_window_frames=p["decode_nms_window_frames"],
        displacements=displacements if p["use_displacement_refinement"] else None,
        displacement_max_frames=p["displacement_max_frames"],
        action_scores=action_scores,
        team_scores=team_scores,
    )
    spotted_count = len(predictions)
    predictions = reject_background_dominated_spots(
        predictions,
        action_scores,
        fps_infer,
    )
    result = {
        "video_path": video.video_path,
        "fps": fps_infer,
        "predictions": predictions,
        "rejected_by_background": spotted_count - len(predictions),
    }
    confidence_path = resolve_frame_confidence_path(
        output_path,
        frame_confidence_path,
        write_frame_confidences,
    )

    if output_path is not None:
        _write_json(output_path, result)
    if confidence_path is not None:
        frame_confidences = frame_confidence_distribution(
            action_scores,
            fps=fps_infer,
            team_scores=team_scores,
            video_path=video.video_path,
        )
        xlsx_path = _write_frame_confidence_csv(
            confidence_path,
            frame_confidences,
            predictions,
        )
        result["frame_confidence_path"] = confidence_path
        result["frame_confidence_xlsx_path"] = xlsx_path

    if output_path is not None:
        print(f"Saved {len(predictions)} predictions to {output_path}")
        if confidence_path is not None:
            print(f"Saved per-frame action confidences to {confidence_path}")
            print(f"Saved highlighted confidence table to {result['frame_confidence_xlsx_path']}")
        rejected = spotted_count - len(predictions)
        if rejected:
            print(
                f"Rejected {rejected} spots where background was above 0.53 "
                "and more than 0.15 above the spotted action"
            )
        _open_spotting_viewer(output_path)

    return result


def _open_spotting_viewer(predictions_path: str) -> None:
    """Open the action-spotting viewer on the file just written."""
    from custom_ballspotting.viewer import serve_predictions

    for port in range(8765, 8770):
        try:
            serve_predictions(predictions_path, port=port)
            return
        except OSError:
            continue
    print("Action spotting viewer could not bind a local port")


def infer_video_param_names() -> frozenset[str]:
    """Parameter names accepted by :func:`infer_video` (for CLI / config filtering)."""
    return frozenset(inspect.signature(infer_video).parameters)


def resolve_frame_confidence_path(
    output_path: str | None,
    frame_confidence_path: str | None,
    write_frame_confidences: bool | None,
) -> str | None:
    """Pick the CSV path for per-frame confidences, or ``None`` to skip the write."""
    if write_frame_confidences is False:
        return None
    if frame_confidence_path:
        return _csv_confidence_path(frame_confidence_path)
    if output_path is None:
        return None
    root, ext = os.path.splitext(output_path)
    if ext.lower() == ".json":
        return root + ".frame_confidences.csv"
    return output_path + ".frame_confidences.csv"


def frame_confidence_distribution(
    action_scores: np.ndarray,
    *,
    fps: float,
    team_scores: np.ndarray | None = None,
    video_path: str | None = None,
    scored_frames: np.ndarray | None = None,
) -> dict:
    """Per-frame action confidence for every action, aligned like prediction JSON.

    ``action_scores`` is the dense matrix from :func:`score_video`: one row per
    original video frame, column 0 background, then one column per :class:`Action`.
    Frames that were never scored (stride gaps, clip padding) are omitted.
    ``positions`` are milliseconds from the start of the video, same as prediction
    ``position``. ``confidence`` and ``team_confidences`` use the same names as
    each prediction record, but the values are the full time series.
    """
    if scored_frames is None:
        scored_frames = np.flatnonzero(action_scores.sum(axis=1) > 1e-6)
    else:
        scored_frames = np.asarray(scored_frames, dtype=np.int64)

    frames = [int(idx) for idx in scored_frames]
    positions = [int(idx / fps * 1000) for idx in frames]
    confidence: dict[str, list[float]] = {
        "background": [_json_float(value) for value in action_scores[scored_frames, 0]],
    }
    team_confidences: dict[str, dict[str, list[float]]] = {}
    for action_idx, action in enumerate(Action):
        values = action_scores[scored_frames, action_idx + 1]
        confidence[action.value] = [_json_float(value) for value in values]
        if team_scores is not None:
            team_confidences[action.value] = {
                "left": [_json_float(value) for value in team_scores[scored_frames, action_idx, 0]],
                "right": [_json_float(value) for value in team_scores[scored_frames, action_idx, 1]],
            }

    distribution: dict = {
        "fps": float(fps),
        "frames": frames,
        "positions": positions,
        "confidence": confidence,
    }
    if video_path is not None:
        distribution = {"video_path": video_path, **distribution}
    if team_confidences:
        distribution["team_confidences"] = team_confidences
    return distribution


def _json_float(value: float) -> float:
    return round(float(value), 6)


def _write_json(path: str, payload: dict) -> None:
    out_parent = os.path.dirname(os.path.abspath(path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _csv_confidence_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    if ext.lower() == ".json":
        return root + ".csv"
    if ext.lower() != ".csv":
        return path + ".csv"
    return path


def _write_frame_confidence_csv(
    path: str,
    distribution: dict,
    predictions: list[dict] | None = None,
) -> str:
    """Write one row per scored frame, plus an .xlsx copy with spotted cells filled.

    Each action column is the action-head confidence used for peak picking.
    Spotted rows wrap ``frame``, ``position_ms``, and the action value in
    ``[...]`` so those three cells stand out in the CSV. The spreadsheet
    fills the same three cells.
    """
    actions = list(distribution["confidence"])
    fieldnames = ["frame", "position_ms", "spotted_action", *actions]
    frames = distribution["frames"]
    positions = distribution["positions"]
    labels_at_position = _spotted_labels_by_position(
        [int(position) for position in positions],
        predictions or [],
    )

    out_parent = os.path.dirname(os.path.abspath(path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index, frame in enumerate(frames):
            position = int(positions[index])
            labels = labels_at_position.get(position, [])
            row: dict[str, object] = {
                "frame": _marked_csv_cell(int(frame)) if labels else int(frame),
                "position_ms": _marked_csv_cell(position) if labels else position,
                "spotted_action": ",".join(labels),
            }
            for action in actions:
                value = distribution["confidence"][action][index]
                row[action] = _marked_csv_cell(value) if action in labels else value
            writer.writerow(row)
    xlsx_path = os.path.splitext(path)[0] + ".xlsx"
    _write_frame_confidence_xlsx(xlsx_path, distribution, predictions or [])
    return xlsx_path


def _marked_csv_cell(value: object) -> str:
    return f"[{value}]"


def _spotted_labels_by_position(
    positions: list[int],
    predictions: list[dict],
    *,
    tolerance_ms: int = 200,
) -> dict[int, list[str]]:
    """Map each table ``position_ms`` to the action names spotted on that frame."""
    available = [int(position) for position in positions]
    available_set = set(available)
    labels: dict[int, list[str]] = {}
    if not available:
        return labels
    for prediction in predictions:
        label = str(prediction.get("label", ""))
        if not label:
            continue
        target = int(prediction["position"])
        if target in available_set:
            matched = target
        else:
            nearest = min(available, key=lambda position: abs(position - target))
            if abs(nearest - target) > tolerance_ms:
                continue
            matched = nearest
        names = labels.setdefault(matched, [])
        if label not in names:
            names.append(label)
    return labels


def _spotted_positions(
    positions: list[int],
    predictions: list[dict],
    *,
    tolerance_ms: int = 200,
) -> set[tuple[int, str]]:
    """Map each prediction to a table ``position_ms`` and its action label."""
    labels = _spotted_labels_by_position(
        positions,
        predictions,
        tolerance_ms=tolerance_ms,
    )
    return {
        (position, label)
        for position, names in labels.items()
        for label in names
    }


def _xlsx_col(index: int) -> str:
    letters = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _write_frame_confidence_xlsx(
    path: str,
    distribution: dict,
    predictions: list[dict],
) -> None:
    actions = list(distribution["confidence"])
    headers = ["frame", "position_ms", "spotted_action", *actions]
    frames = distribution["frames"]
    positions = [int(position) for position in distribution["positions"]]
    labels_at_position = _spotted_labels_by_position(positions, predictions)
    spotted = {
        (position, label)
        for position, names in labels_at_position.items()
        for label in names
    }
    action_columns = {action: column for column, action in enumerate(actions, start=4)}

    rows_xml: list[str] = []
    header_cells = []
    for column, name in enumerate(headers, start=1):
        ref = f"{_xlsx_col(column)}1"
        header_cells.append(
            f'<c r="{ref}" t="inlineStr" s="1"><is><t>{_xml_escape(name)}</t></is></c>'
        )
    rows_xml.append(f'<row r="1">{"".join(header_cells)}</row>')
    for index, frame in enumerate(frames):
        row_number = index + 2
        position = positions[index]
        names = labels_at_position.get(position, [])
        row_style = ' s="2"' if names else ""
        spotted_name = ",".join(names)
        cells = [
            f'<c r="A{row_number}"{row_style}><v>{int(frame)}</v></c>',
            f'<c r="B{row_number}"{row_style}><v>{position}</v></c>',
            (
                f'<c r="C{row_number}" t="inlineStr"{row_style}>'
                f"<is><t>{_xml_escape(spotted_name)}</t></is></c>"
            ),
        ]
        for action in actions:
            column = action_columns[action]
            ref = f"{_xlsx_col(column)}{row_number}"
            style = ' s="2"' if (position, action) in spotted else ""
            value = distribution["confidence"][action][index]
            cells.append(f'<c r="{ref}"{style}><v>{value}</v></c>')
        rows_xml.append(f'<row r="{row_number}">{"".join(cells)}</row>')

    sheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(rows_xml)}</sheetData></worksheet>"
    )
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/></patternFill></fill>
  </fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="3">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
    <xf numFmtId="0" fontId="0" fillId="2" borderId="0" xfId="0" applyFill="1"/>
  </cellXfs>
</styleSheet>
"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="frame_confidences" sheetId="1" r:id="rId1"/></sheets>
</workbook>
"""
    workbook_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>
"""
    out_parent = os.path.dirname(os.path.abspath(path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr("xl/styles.xml", styles)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)


def score_video(
    model,
    clips,
    loader,
    device: str,
    return_displacements: bool = False,
    return_components: bool = False,
):
    if not clips:
        raise ValueError("No clips generated for inference.")
    last_frame = max(frame.original_video_frame_nr for clip in clips for frame in clip.frames)
    scores = np.zeros((last_frame + 1, NUM_TEAM_ACTION_CLASSES + 1), dtype=np.float32)
    action_scores = np.zeros((last_frame + 1, NUM_ACTION_CLASSES + 1), dtype=np.float32)
    team_scores = np.zeros((last_frame + 1, NUM_ACTION_CLASSES, 2), dtype=np.float32)
    displacement_sums = np.zeros(last_frame + 1, dtype=np.float32)
    counts = np.zeros((last_frame + 1, 1), dtype=np.float32)

    clip_offset = 0
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), desc="scoring", disable=not sys.stderr.isatty()):
            use_cuda = device == "cuda"
            clip_tensor = batch["clip_tensor"].to(device, non_blocking=use_cuda).float()
            with torch.amp.autocast(device_type=device, enabled=device == "cuda"):
                outputs = model(clip_tensor, inference=True)
                joint_probs, action_probs, team_probs = team_action_probabilities(outputs)
                probs = joint_probs.detach().cpu().numpy()
                action_probs_np = action_probs.detach().cpu().numpy()
                team_probs_np = team_probs.detach().cpu().numpy()
                displacements = outputs["displacement"].detach().cpu().numpy()
            for batch_idx in range(probs.shape[0]):
                clip = clips[clip_offset + batch_idx]
                cap = clip.logits_aggregate_timesteps
                span = len(clip.frames) if cap is None else cap
                for frame_idx, frame in enumerate(clip.frames):
                    if frame_idx >= span:
                        break
                    original_frame = frame.original_video_frame_nr
                    scores[original_frame] += probs[batch_idx, frame_idx]
                    action_scores[original_frame] += action_probs_np[batch_idx, frame_idx]
                    team_scores[original_frame] += team_probs_np[batch_idx, frame_idx]
                    displacement_sums[original_frame] += displacements[batch_idx, frame_idx]
                    counts[original_frame] += 1
            clip_offset += probs.shape[0]
    averaged_scores = scores / np.maximum(counts, 1.0)
    averaged_action_scores = action_scores / np.maximum(counts, 1.0)
    averaged_team_scores = team_scores / np.maximum(counts[:, None], 1.0)
    if not return_displacements:
        if return_components:
            return averaged_scores, averaged_action_scores, averaged_team_scores
        return averaged_scores
    averaged_displacements = displacement_sums / np.maximum(counts[:, 0], 1.0)
    if return_components:
        return averaged_scores, averaged_displacements, averaged_action_scores, averaged_team_scores
    return averaged_scores, averaged_displacements


def scores_to_predictions(
    scores,
    fps: float,
    threshold: float,
    decode_thresholds: dict[str, float] | None = None,
    decode_nms_window_frames: dict[str, int] | None = None,
    displacements: np.ndarray | None = None,
    displacement_max_frames: int = 4,
    action_scores: np.ndarray | None = None,
    team_scores: np.ndarray | None = None,
):
    thresholds = dict(DEFAULT_DECODE_THRESHOLDS)
    thresholds.update(decode_thresholds or {})
    nms_windows = dict(DEFAULT_DECODE_NMS_WINDOW_FRAMES)
    nms_windows.update(decode_nms_window_frames or {})

    predictions = []
    for action_idx, action in enumerate(Action):
        if action_scores is not None:
            class_scores = action_scores[:, action_idx + 1]
        else:
            left_col = action_idx + 1
            right_col = action_idx + 1 + NUM_ACTION_CLASSES
            class_scores = scores[:, left_col] + scores[:, right_col]
        min_score = max(threshold, thresholds.get(action.value, threshold))
        candidate_indices = local_peak_indices(class_scores, min_score)
        if candidate_indices.size == 0:
            continue
        candidates = refine_prediction_candidates(
            candidate_indices,
            class_scores,
            displacements,
            displacement_max_frames=displacement_max_frames,
            last_frame=scores.shape[0] - 1,
        )
        kept = non_maximum_suppression_candidates(
            candidates,
            window_frames=nms_windows.get(action.value, 6),
        )
        for frame_idx, confidence in kept:
            position = int(frame_idx / fps * 1000)
            action_confidence = float(confidence)
            if team_scores is not None:
                left_team_confidence = float(team_scores[frame_idx, action_idx, 0])
                right_team_confidence = float(team_scores[frame_idx, action_idx, 1])
                selected_team_idx = 0 if left_team_confidence >= right_team_confidence else 1
            else:
                left_col = action_idx + 1
                right_col = action_idx + 1 + NUM_ACTION_CLASSES
                left_team_confidence = float(scores[frame_idx, left_col])
                right_team_confidence = float(scores[frame_idx, right_col])
                denom = left_team_confidence + right_team_confidence
                if denom > 0:
                    left_team_confidence /= denom
                    right_team_confidence /= denom
                selected_team_idx = 0 if left_team_confidence >= right_team_confidence else 1
            selected_team_confidence = (
                left_team_confidence if selected_team_idx == 0 else right_team_confidence
            )
            team = "left" if selected_team_idx == 0 else "right"
            joint_confidence = action_confidence * selected_team_confidence
            predictions.append(
                {
                    "label": action.value,
                    "team": team,
                    "position": position,
                    "gameTime": format_game_time(position),
                    "confidence": action_confidence,
                    "joint_confidence": joint_confidence,
                    "action_confidence": action_confidence,
                    "team_confidence": selected_team_confidence,
                    "team_confidences": {
                        "left": left_team_confidence,
                        "right": right_team_confidence,
                    },
                }
            )
    predictions.sort(key=lambda item: item["position"])
    return predictions


def _frame_for_position(position_ms: int, fps: float, n_frames: int) -> int:
    """Recover the frame index that ``scores_to_predictions`` encoded as milliseconds."""
    approx = int(round(position_ms / 1000.0 * fps))
    start = max(0, approx - 2)
    end = min(n_frames, approx + 3)
    for frame in range(start, end):
        if int(frame / fps * 1000) == position_ms:
            return frame
    return min(max(approx, 0), n_frames - 1)


def reject_background_dominated_spots(
    predictions: list[dict],
    action_scores: np.ndarray | None,
    fps: float,
    *,
    tr_back: float = 0.53,
    con_dif_tr: float = 0.15,
) -> list[dict]:
    """Drop a spotted action when background dominates it.

    A spot is rejected when background is higher than ``tr_back`` and the
    background confidence exceeds the spotted action by more than ``con_dif_tr``.
    """
    if action_scores is None or action_scores.size == 0:
        return predictions
    n_frames = int(action_scores.shape[0])
    kept: list[dict] = []
    for prediction in predictions:
        frame = _frame_for_position(int(prediction["position"]), fps, n_frames)
        background = float(action_scores[frame, 0])
        action_confidence = float(
            prediction.get("action_confidence", prediction.get("confidence", 0.0))
        )
        if background > tr_back and (background - action_confidence) > con_dif_tr:
            continue
        kept.append(prediction)
    return kept


def local_peak_indices(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return one best frame per contiguous above-threshold score island."""
    candidate_indices = np.where(scores >= threshold)[0]
    if candidate_indices.size == 0:
        return candidate_indices

    peaks: list[int] = []
    start = int(candidate_indices[0])
    prev = start
    for raw_idx in candidate_indices[1:]:
        idx = int(raw_idx)
        if idx == prev + 1:
            prev = idx
            continue
        peaks.append(best_index_in_span(scores, start, prev))
        start = prev = idx
    peaks.append(best_index_in_span(scores, start, prev))
    return np.asarray(peaks, dtype=np.int64)


def best_index_in_span(scores: np.ndarray, start: int, end: int) -> int:
    span_scores = scores[start : end + 1]
    return int(start + np.argmax(span_scores))


def refine_prediction_candidates(
    peak_indices: np.ndarray,
    class_scores: np.ndarray,
    displacements: np.ndarray | None,
    *,
    displacement_max_frames: int,
    last_frame: int,
) -> list[tuple[int, float]]:
    candidates: list[tuple[int, float]] = []
    max_abs = max(0, int(displacement_max_frames))
    for raw_idx in peak_indices:
        peak_idx = int(raw_idx)
        refined_idx = peak_idx
        if displacements is not None and max_abs > 0:
            displacement = float(displacements[peak_idx])
            if math.isfinite(displacement) and abs(displacement) <= max_abs:
                refined_idx = int(round(peak_idx - displacement))
                refined_idx = max(0, min(last_frame, refined_idx))
        candidates.append((refined_idx, float(class_scores[peak_idx])))
    return candidates


def non_maximum_suppression_candidates(
    candidates: list[tuple[int, float]],
    window_frames: int,
) -> list[tuple[int, float]]:
    ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
    kept: list[tuple[int, float]] = []
    for frame_idx, confidence in ranked:
        if all(abs(frame_idx - kept_frame) > window_frames for kept_frame, _ in kept):
            kept.append((int(frame_idx), float(confidence)))
    return sorted(kept, key=lambda item: item[0])


def non_maximum_suppression(indices, scores, window_frames: int):
    indices = sorted(indices, key=lambda idx: scores[idx], reverse=True)
    kept: list[int] = []
    for idx in indices:
        if all(abs(idx - kept_idx) > window_frames for kept_idx in kept):
            kept.append(int(idx))
    return sorted(kept)


def format_game_time(position_ms: int) -> str:
    total_seconds = position_ms // 1000
    half = 1 if total_seconds < 45 * 60 else 2
    seconds_in_half = total_seconds if half == 1 else total_seconds - 45 * 60
    return f"{half} - {seconds_in_half // 60:02d}:{seconds_in_half % 60:02d}"
