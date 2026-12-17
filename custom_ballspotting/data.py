import bisect
import dataclasses
import json
import multiprocessing
import os
import random
import shutil
import struct
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Iterable

import cv2
import torch
import torchvision
from torch.utils.data import Dataset
from torchvision.transforms.v2.functional import hflip
from tqdm import tqdm

from custom_ballspotting.actions import (
    Action,
    BACKGROUND_DEAD_BALL,
    BACKGROUND_IN_PLAY,
    PLAY_PAUSE,
    PLAY_RESUME,
    action_to_index,
    dead_ball_frame_intervals,
)
from custom_ballspotting.augmentations import (
    augment_with_camera_movement,
    crop_video,
    resize_frame,
)

GROUND_TRUTH_JSON = "ground_truth.json"
SOCCERNET_BALL_LABELS_JSON = "Labels-ball.json"
# One file per video. Thousands of individual JPEGs make a single disk spend its
# time creating files; a sequential bundle keeps the drive writing data.
FRAME_BUNDLE_SUFFIX = ".cbjf"
_BUNDLE_MAGIC = b"CBJF"
_BUNDLE_HEADER = struct.Struct("<4sIIQ")  # magic, version, count, index_offset
_BUNDLE_ENTRY = struct.Struct("<IQI")  # frame_nr, offset, length
_JPEG_QUALITY = 95
_bundle_cache: dict[str, "_FrameBundle"] = {}
_bundle_cache_lock = threading.Lock()


@dataclasses.dataclass(frozen=True)
class Annotation:
    label: Action
    position: int
    #: ``foot``, ``head``, ``body``, or ``hand`` when the source label has it.
    body_part: str | None = None

    def frame_nr(self, fps: float) -> int:
        return int(self.position / 1000 * fps)


@dataclasses.dataclass(frozen=True)
class PlayMark:
    """A ``pause`` or ``resume`` mark. Not an action class."""

    kind: str
    position: int

    def frame_nr(self, fps: float) -> int:
        return int(self.position / 1000 * fps)


@dataclasses.dataclass(frozen=True)
class Frame:
    frame_path: str
    annotation: Annotation | None = None
    #: Set when ``frame_path`` is a frame bundle rather than ``{frame}.jpg``.
    frame_nr: int | None = None

    @property
    def original_video_frame_nr(self) -> int:
        if self.frame_nr is not None:
            return self.frame_nr
        return int(Path(self.frame_path).stem)


@dataclasses.dataclass
class VideoRecord:
    video_path: str
    annotations: list[Annotation]
    play_marks: list[PlayMark] = dataclasses.field(default_factory=list)
    video_id: str | None = None
    #: Path fragment ``league/season/match`` for SoccerNet ``mAPevaluateTest`` (ground-truth ZIP).
    #: Set via ``ground_truth.json`` / ``Labels-ball.json`` keys ``soccernet_game_id`` or ``UrlLocal``,
    #: or inferred as the first three segments of ``video_id`` when applicable.
    soccernet_game_id: str | None = None

    @cached_property
    def dead_ball_bounds(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Inclusive frame bounds of dead-ball spans. Computed once per video."""
        fps = self.metadata_fps
        intervals = dead_ball_frame_intervals(self.play_marks, fps if fps and fps > 0 else 25.0)
        return tuple(start for start, _ in intervals), tuple(end for _, end in intervals)

    @cached_property
    def metadata_fps(self) -> float:
        capture = cv2.VideoCapture(self.video_path)
        try:
            return float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()

    @cached_property
    def frame_count(self) -> int:
        capture = cv2.VideoCapture(self.video_path)
        try:
            return max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            capture.release()

    @cached_property
    def frames_path(self) -> str:
        base = os.path.basename(self.video_path)
        return os.path.join(os.path.dirname(self.video_path), f".frames_{base}")

    @cached_property
    def bundle_path(self) -> str:
        return self.frames_path + FRAME_BUNDLE_SUFFIX

    def has_extracted_frames(self) -> bool:
        return os.path.isfile(self.bundle_path) or os.path.isdir(self.frames_path)

    def saved_frame_numbers(self) -> list[int]:
        """Frame numbers actually stored, in order. Stride extraction leaves gaps."""
        if os.path.isfile(self.bundle_path) and _bundle_is_complete(self.bundle_path):
            return [int(frame_nr) for frame_nr, _offset, _length in read_bundle_index(self.bundle_path)]
        if not os.path.isdir(self.frames_path):
            return []
        numbers = [
            int(path.stem)
            for path in Path(self.frames_path).glob("*.jpg")
            if path.stem.isdigit()
        ]
        numbers.sort()
        return numbers

    def frames_are_contiguous(self) -> bool:
        """True when every frame from 0 through the last saved frame is stored."""
        numbers = self.saved_frame_numbers()
        if not numbers or numbers[0] != 0:
            return False
        return all(right == left + 1 for left, right in zip(numbers, numbers[1:]))

    def play_video(self):
        capture = cv2.VideoCapture(self.video_path)
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                yield frame
        finally:
            capture.release()

    def extract_frames(
        self,
        stride: int = 2,
        target_width: int = 1280,
        target_height: int = 720,
        radius_seconds: int | None = None,
        save_all: bool = False,
        write_workers: int = 8,
        show_progress: bool = True,
        progress_position: int | None = None,
    ) -> int:
        forced_frames = {ann.frame_nr(self.metadata_fps) for ann in self.annotations}
        if radius_seconds is not None:
            radius = int(radius_seconds * self.metadata_fps)
            expanded = set(forced_frames)
            for frame_nr in forced_frames:
                expanded |= set(range(frame_nr - radius, frame_nr + radius + 1, stride))
            forced_frames = expanded

        label = self.video_id or Path(self.video_path).stem
        workers = max(1, write_workers)

        def keep(frame_nr: int) -> bool:
            return save_all or frame_nr % stride == 0 or frame_nr in forced_frames

        frames = self._grab_frames(keep)
        if show_progress:
            total = self.frame_count
            frames = tqdm(
                frames,
                total=total or None,
                desc=f"extracting {label}",
                unit="frame",
                position=0 if progress_position is None else progress_position,
                leave=True,
                mininterval=0.2,
                dynamic_ncols=True,
            )

        return self._write_frame_bundle(
            frames,
            workers=workers,
            target_width=target_width,
            target_height=target_height,
        )

    def _write_frame_bundle(self, frames, *, workers: int, target_width: int, target_height: int) -> int:
        """Append every JPEG to one file, in frame order, from a single writer."""
        final_path = self.bundle_path
        tmp_path = f"{final_path}.{os.getpid()}.partial"
        _remove_stale_partials(final_path)
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]

        def _encode(frame_nr: int, frame):
            resized = resize_frame(frame, target_height=target_height, target_width=target_width)
            ok, encoded = cv2.imencode(".jpg", resized, encode_params)
            if not ok:
                raise RuntimeError(f"Failed to encode frame {frame_nr} for {self.video_path}")
            return frame_nr, encoded

        index: list[tuple[int, int, int]] = []
        pending: deque = deque()
        saved = 0
        max_pending = workers * 2
        try:
            with open(tmp_path, "w+b", buffering=8 * 1024 * 1024) as handle:
                handle.write(b"\0" * _BUNDLE_HEADER.size)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for frame_nr, frame in frames:
                        if frame is None:
                            continue
                        pending.append(pool.submit(_encode, frame_nr, frame))
                        saved += 1
                        _write_ready_frames(handle, pending, index, wait_for_head=False)
                        if len(pending) >= max_pending:
                            _write_ready_frames(handle, pending, index, wait_for_head=True)
                while pending:
                    _write_ready_frames(handle, pending, index, wait_for_head=True)
                _finish_frame_bundle(handle, index)
            _publish_bundle(tmp_path, final_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
        return saved

    def _grab_frames(self, keep):
        """Decode in order. Copy a frame out only when it will be saved.

        ``grab`` advances the decoder. ``retrieve`` is the expensive copy into
        a BGR image, so skipped frames never pay for it.
        """
        capture = cv2.VideoCapture(self.video_path)
        try:
            frame_nr = 0
            while True:
                if not capture.grab():
                    break
                frame = None
                if keep(frame_nr):
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                yield frame_nr, frame
                frame_nr += 1
        finally:
            capture.release()

    @property
    def frames(self) -> list[Frame]:
        annotations_by_frame = {
            ann.frame_nr(self.metadata_fps): ann for ann in self.annotations
        }
        bundle = self.bundle_path
        if os.path.isfile(bundle):
            return [
                Frame(
                    frame_path=bundle,
                    annotation=annotations_by_frame.get(frame_nr),
                    frame_nr=frame_nr,
                )
                for frame_nr, _offset, _length in read_bundle_index(bundle)
            ]
        if not os.path.isdir(self.frames_path):
            raise FileNotFoundError(f"Frames missing at {bundle}; extract first.")
        frame_files = sorted(
            os.listdir(self.frames_path), key=lambda name: int(Path(name).stem)
        )
        return [
            Frame(
                frame_path=os.path.join(self.frames_path, frame_file),
                annotation=annotations_by_frame.get(int(Path(frame_file).stem)),
            )
            for frame_file in frame_files
        ]

    def get_clips(self, accepted_gap: int = 2) -> list["VideoClip"]:
        clips: list[VideoClip] = []
        current: list[Frame] = []
        for frame in self.frames:
            if current and frame.original_video_frame_nr - current[-1].original_video_frame_nr > accepted_gap:
                clips.append(VideoClip(current, self))
                current = []
            current.append(frame)
        if current:
            clips.append(VideoClip(current, self))
        return clips


@dataclasses.dataclass(frozen=True)
class VideoClip:
    frames: list[Frame]
    source_video: VideoRecord
    #: If set (e.g. short video padded with repeated boundary frames up to temporal length),
    #: only logits at timesteps ``0 .. n-1`` are fused into ``score_video``. Padded repeats
    #: still feed the model but must not skew per-frame aggregates.
    logits_aggregate_timesteps: int | None = None

    @property
    def has_events(self) -> bool:
        return any(frame.annotation is not None for frame in self.frames)

    @property
    def unique_annotations(self) -> list[Annotation]:
        return [frame.annotation for frame in self.frames if frame.annotation is not None]

    def split(
        self, clip_frames_count: int, overlap: int, *, pad_if_shorter: bool = False
    ) -> list["VideoClip"]:
        step = clip_frames_count - overlap
        if step <= 0:
            raise ValueError("overlap must be smaller than clip_frames_count")
        clips: list[VideoClip] = []
        n = len(self.frames)
        if n == 0:
            return clips

        if n < clip_frames_count:
            if not pad_if_shorter:
                return clips

            # Inference-only: temporal model requires ``clip_frames_count`` tensors. Pad using
            # the final extracted frame; ``logits_aggregate_timesteps`` skips padded timesteps
            # during score fusion. Training callers keep ``pad_if_shorter=False`` (skip shorts).
            tail = list(self.frames) + [self.frames[-1]] * (clip_frames_count - n)
            return [
                VideoClip(
                    tail,
                    self.source_video,
                    logits_aggregate_timesteps=n,
                )
            ]

        for i in range(0, n, step):
            frames = self.frames[i : i + clip_frames_count]
            if len(frames) == clip_frames_count:
                clips.append(VideoClip(frames, self.source_video))

        # Always cover the tail. If the last regular clip does not reach the final
        # frame, anchor one more clip at the end of the sequence. score_video handles
        # overlapping clips via per-frame score averaging, so double-counting is fine.
        if n >= clip_frames_count:
            if not clips or clips[-1].frames[-1] != self.frames[-1]:
                clips.append(VideoClip(self.frames[-clip_frames_count:], self.source_video))

        return clips


@dataclasses.dataclass
class TDeedClip:
    origin: VideoClip
    clip_tensor: torch.Tensor
    action_label_ids: torch.Tensor
    displacement: torch.Tensor
    profile: dict[str, float] | None = None

    @classmethod
    def from_clip(
        cls,
        clip: VideoClip,
        displacement_radius: int = 4,
        flip_proba: float = 0.0,
        camera_move_proba: float = 0.0,
        crop_proba: float = 0.0,
        crop_size: float = 0.9,
        device: str | None = None,
        image_executor: ThreadPoolExecutor | None = None,
        profile: bool = False,
        profile_label: str = "",
    ):
        item_start_t = time.perf_counter()
        num_frames = len(clip.frames)
        action_label_ids = torch.zeros(num_frames, dtype=torch.long)
        displacement = torch.zeros(num_frames, dtype=torch.float32)

        flip = random.random() < flip_proba

        for idx, frame in enumerate(clip.frames):
            if frame.annotation is None:
                continue
            action_idx = action_to_index(frame.annotation.label)
            valid_offsets = range(
                max(-displacement_radius, -idx),
                min(displacement_radius, num_frames - idx - 1) + 1,
            )
            for offset in valid_offsets:
                target_idx = idx + offset
                action_label_ids[target_idx] = action_idx
                displacement[idx + offset] = float(offset)
        _mark_dead_ball_background(clip, action_label_ids)
        label_done_t = time.perf_counter()

        def decode_blob(blob: bytes):
            encoded = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
            img = torchvision.io.decode_jpeg(encoded)
            return hflip(img) if flip else img

        def load_jpeg_file(frame: Frame):
            img = torchvision.io.read_image(frame.frame_path)
            return hflip(img) if flip else img

        paths = [frame.frame_path for frame in clip.frames]
        bundle_path = paths[0] if paths else ""
        use_bundle = bool(paths) and bundle_path.endswith(FRAME_BUNDLE_SUFFIX) and all(
            path == bundle_path for path in paths
        )
        if use_bundle:
            blobs = open_frame_bundle(bundle_path).read_jpegs(
                [frame.original_video_frame_nr for frame in clip.frames]
            )
            work = blobs
            load = decode_blob
        else:
            work = clip.frames
            load = load_jpeg_file
        if image_executor is None:
            with ThreadPoolExecutor() as executor:
                imgs = list(executor.map(load, work))
        else:
            imgs = list(image_executor.map(load, work))
        read_done_t = time.perf_counter()
        clip_tensor = torch.stack(imgs, dim=0)
        stack_done_t = time.perf_counter()
        if device is not None:
            clip_tensor = clip_tensor.to(device)
            if profile and torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
        move_done_t = time.perf_counter()
        if random.random() < camera_move_proba:
            clip_tensor = augment_with_camera_movement(clip_tensor)
        if random.random() < crop_proba:
            clip_tensor = crop_video(
                clip_tensor,
                crop_size_h=int(clip_tensor.shape[2] * crop_size),
                crop_size_w=int(clip_tensor.shape[3] * crop_size),
            )
        if profile and device is not None and torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        aug_done_t = time.perf_counter()
        profile_metrics = {
            "label_s": label_done_t - item_start_t,
            "read_s": read_done_t - label_done_t,
            "stack_s": stack_done_t - read_done_t,
            "move_s": move_done_t - stack_done_t,
            "augment_s": aug_done_t - move_done_t,
            "total_s": aug_done_t - item_start_t,
        }
        if profile:
            print(
                "data profile "
                f"{profile_label} "
                f"frames={num_frames} "
                f"flip={int(flip)} "
                f"device={device or 'cpu'} "
                f"label_s={profile_metrics['label_s']:.4f} "
                f"read_s={profile_metrics['read_s']:.4f} "
                f"stack_s={profile_metrics['stack_s']:.4f} "
                f"move_s={profile_metrics['move_s']:.4f} "
                f"augment_s={profile_metrics['augment_s']:.4f} "
                f"total_s={profile_metrics['total_s']:.4f}",
                flush=True,
            )
        return cls(
            origin=clip,
            # Match dudek's training path: when training on CUDA, each clip is moved
            # sample-by-sample before DataLoader collation, avoiding a huge CPU batch copy.
            clip_tensor=clip_tensor.float() if device is not None else clip_tensor,
            action_label_ids=action_label_ids.to(device) if device is not None else action_label_ids,
            displacement=displacement.to(device) if device is not None else displacement,
            profile=profile_metrics if profile else None,
        )


def _mark_dead_ball_background(clip: VideoClip, action_label_ids: torch.Tensor) -> None:
    """Relabel still-background frames that fall inside a precomputed dead-ball span."""
    starts, ends = clip.source_video.dead_ball_bounds
    if not starts:
        return
    for idx, frame in enumerate(clip.frames):
        if int(action_label_ids[idx]) != BACKGROUND_IN_PLAY:
            continue
        frame_nr = frame.original_video_frame_nr
        interval = bisect.bisect_right(starts, frame_nr) - 1
        if interval >= 0 and frame_nr <= ends[interval]:
            action_label_ids[idx] = BACKGROUND_DEAD_BALL


class CustomTDeedDataset(Dataset):
    def __init__(
        self,
        clips: list[VideoClip],
        displacement_radius: int = 4,
        flip_proba: float = 0.0,
        camera_move_proba: float = 0.0,
        crop_proba: float = 0.0,
        even_choice_proba: float = 0.0,
        enforced_epoch_size: int | None = None,
        device: str | None = None,
        profile_items: int = 0,
    ):
        self.clips = clips
        self.displacement_radius = displacement_radius
        self.flip_proba = flip_proba
        self.camera_move_proba = camera_move_proba
        self.crop_proba = crop_proba
        self.even_choice_proba = even_choice_proba
        self.enforced_epoch_size = enforced_epoch_size
        self.device = device
        self._image_executor = ThreadPoolExecutor(max_workers=8)
        self.profile_items = profile_items
        self._profile_seen = 0
        self.clip_ids_by_label: dict[Action, list[int]] = {action: [] for action in Action}
        seen_videos: set[int] = set()
        for idx, clip in enumerate(self.clips):
            for annotation in clip.unique_annotations:
                self.clip_ids_by_label[annotation.label].append(idx)
            video = clip.source_video
            video_key = id(video)
            if video_key not in seen_videos:
                seen_videos.add(video_key)
                # Fill the cached bounds in the parent process so workers do not
                # recompute them, and so the per-clip label pass is a bisect only.
                _ = video.dead_ball_bounds

    def __del__(self):
        executor = getattr(self, "_image_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def __getstate__(self):
        # ThreadPoolExecutor is not pickleable / pickling queues breaks DataLoader workers
        # (spawn on Windows picks the whole dataset).
        state = self.__dict__.copy()
        state.pop("_image_executor", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._image_executor = ThreadPoolExecutor(max_workers=8)

    def __len__(self):
        return self.enforced_epoch_size or len(self.clips)

    def __getitem__(self, idx):
        original_idx = idx
        if self.enforced_epoch_size is not None:
            idx = random.randrange(len(self.clips))
        if self.even_choice_proba and random.random() < self.even_choice_proba:
            populated = [ids for ids in self.clip_ids_by_label.values() if ids]
            if populated:
                idx = random.choice(random.choice(populated))
        profile = self._profile_seen < self.profile_items
        if profile:
            self._profile_seen += 1
        item = TDeedClip.from_clip(
            self.clips[idx],
            displacement_radius=self.displacement_radius,
            flip_proba=self.flip_proba,
            camera_move_proba=self.camera_move_proba,
            crop_proba=self.crop_proba,
            device=self.device,
            image_executor=self._image_executor,
            profile=profile,
            profile_label=f"item={self._profile_seen}/{self.profile_items} idx={idx} requested={original_idx}",
        )
        out = {
            "clip_tensor": item.clip_tensor,
            "action_label_ids": item.action_label_ids,
            "displacement": item.displacement,
        }
        if self.profile_items:
            metrics = item.profile or {}
            out["profile_label_s"] = torch.tensor(metrics.get("label_s", 0.0), dtype=torch.float64)
            out["profile_read_s"] = torch.tensor(metrics.get("read_s", 0.0), dtype=torch.float64)
            out["profile_stack_s"] = torch.tensor(metrics.get("stack_s", 0.0), dtype=torch.float64)
            out["profile_move_s"] = torch.tensor(metrics.get("move_s", 0.0), dtype=torch.float64)
            out["profile_augment_s"] = torch.tensor(metrics.get("augment_s", 0.0), dtype=torch.float64)
            out["profile_total_s"] = torch.tensor(metrics.get("total_s", 0.0), dtype=torch.float64)
            out["profile_count"] = torch.tensor(1.0 if item.profile else 0.0, dtype=torch.float64)
        return out


def find_first_mp4(directory: str | Path) -> str | None:
    """Return absolute path to the first ``*.mp4`` regular file (lexicographic by name)."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return None
    mp4s = sorted(p for p in dir_path.glob("*.mp4") if p.is_file())
    return str(mp4s[0].resolve()) if mp4s else None


def infer_soccernet_game_id_from_video_id(video_id: str | None) -> str | None:
    if not video_id:
        return None
    parts = [p for p in str(video_id).replace("\\", "/").split("/") if p]
    if len(parts) >= 3:
        return "/".join(parts[:3])
    return None


def annotations_from_ground_truth_payload(
    raw: dict,
    *,
    skip_unknown_labels: bool = True,
    unknown_labels_acc: set[str] | None = None,
) -> tuple[list[Annotation], list[PlayMark]]:
    """Parse action events and pause/resume marks from ``ground_truth.json``.

    ``pause`` and ``resume`` are returned separately. They are not action classes.
    """
    actions: list[Annotation] = []
    marks: list[PlayMark] = []
    for item in raw.get("annotations", []):
        label_raw = str(item["label"]).strip().lower()
        pos = int(item["position"])
        if label_raw in {PLAY_PAUSE, PLAY_RESUME}:
            marks.append(PlayMark(kind=label_raw, position=pos))
            continue
        try:
            action = Action(label_raw)
        except ValueError:
            if skip_unknown_labels:
                if unknown_labels_acc is not None:
                    unknown_labels_acc.add(str(label_raw))
                continue
            raise
        body_part = item.get("body_part")
        if isinstance(body_part, str):
            body_part = body_part.strip().lower() or None
        else:
            body_part = None
        actions.append(Annotation(label=action, position=pos, body_part=body_part))
    return actions, marks


def video_record_from_clip_dir(
    clip_dir: Path,
    dataset_root: Path,
    *,
    unknown_labels_acc: set[str] | None = None,
) -> VideoRecord | None:
    """One clip directory: first `*.mp4` + labels JSON."""
    mp4 = find_first_mp4(clip_dir)
    if mp4 is None:
        return None
    labels_path = clip_dir / GROUND_TRUTH_JSON
    if not labels_path.is_file():
        labels_path = clip_dir / SOCCERNET_BALL_LABELS_JSON
    if not labels_path.is_file():
        return None
    with open(labels_path, "r") as f:
        raw = json.load(f)
    annotations, play_marks = annotations_from_ground_truth_payload(
        raw,
        unknown_labels_acc=unknown_labels_acc,
    )
    try:
        rel = clip_dir.relative_to(dataset_root)
    except ValueError:
        rel = clip_dir.resolve()
    video_id = str(rel).replace(os.sep, "/")
    game = raw.get("soccernet_game_id") or raw.get("UrlLocal")
    if not game:
        game = infer_soccernet_game_id_from_video_id(video_id)
    return VideoRecord(
        video_path=mp4,
        annotations=annotations,
        play_marks=play_marks,
        video_id=video_id,
        soccernet_game_id=game,
    )


def load_dataset_records(
    dataset_root: str,
) -> list[VideoRecord]:
    """
    Load clips under dataset_root (recursive): each folder that contains
    ``ground_truth.json`` or dudek/SoccerNet ``Labels-ball.json`` uses the
    lexicographically first ``*.mp4`` regular file in that folder.
    """
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset_root is not a directory: {root}")
    clip_dirs = sorted(
        {p.parent for p in root.rglob(GROUND_TRUTH_JSON)}
        | {p.parent for p in root.rglob(SOCCERNET_BALL_LABELS_JSON)}
    )
    unknown_labels: set[str] = set()
    records: list[VideoRecord] = []
    for clip_dir in clip_dirs:
        rec = video_record_from_clip_dir(
            clip_dir,
            root,
            unknown_labels_acc=unknown_labels,
        )
        if rec is not None:
            records.append(rec)
    if unknown_labels:
        sample = ", ".join(sorted(unknown_labels)[:12])
        more = f" (+{len(unknown_labels) - 12} types)" if len(unknown_labels) > 12 else ""
        warnings.warn(
            f"Skipped annotations whose labels are not in Action enum (types: {sample}{more}). "
            "Extend Action in actions.py or map labels upstream.",
            stacklevel=2,
        )
    return records


class _FrameBundle:
    """Random-access reader for one sequential JPEG bundle."""

    def __init__(self, path: str):
        self.path = path
        self.entries = {
            frame_nr: (offset, length) for frame_nr, offset, length in read_bundle_index(path)
        }
        self._handle = open(path, "rb")
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._handle.close()

    def read_jpeg(self, frame_nr: int) -> bytes:
        return self.read_jpegs([frame_nr])[0]

    def read_jpegs(self, frame_nrs: list[int]) -> list[bytes]:
        """Read many frames in file order under one lock."""
        located: list[tuple[int, int, int]] = []
        for index, frame_nr in enumerate(frame_nrs):
            try:
                offset, length = self.entries[frame_nr]
            except KeyError as exc:
                raise KeyError(f"Frame {frame_nr} is not in {self.path}") from exc
            located.append((offset, length, index))
        located.sort()
        out: list[bytes] = [b""] * len(frame_nrs)
        with self._lock:
            for offset, length, index in located:
                self._handle.seek(offset)
                data = self._handle.read(length)
                if len(data) != length:
                    raise RuntimeError(f"Short read in {self.path}")
                out[index] = data
        return out


def _bundle_is_complete(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        return len(read_bundle_index(path)) > 0
    except (OSError, ValueError):
        return False


def read_bundle_index(path: str) -> list[tuple[int, int, int]]:
    with open(path, "rb") as handle:
        header = handle.read(_BUNDLE_HEADER.size)
        if len(header) != _BUNDLE_HEADER.size:
            raise ValueError(f"Truncated frame bundle: {path}")
        magic, version, count, index_offset = _BUNDLE_HEADER.unpack(header)
        if magic != _BUNDLE_MAGIC or version != 1:
            raise ValueError(f"Unrecognized frame bundle: {path}")
        handle.seek(index_offset)
        blob = handle.read(count * _BUNDLE_ENTRY.size)
    if len(blob) != count * _BUNDLE_ENTRY.size:
        raise ValueError(f"Truncated frame index: {path}")
    return list(_BUNDLE_ENTRY.iter_unpack(blob))


def open_frame_bundle(path: str) -> _FrameBundle:
    with _bundle_cache_lock:
        bundle = _bundle_cache.get(path)
        if bundle is None:
            bundle = _FrameBundle(path)
            _bundle_cache[path] = bundle
        return bundle


def _write_ready_frames(handle, pending: deque, index: list, *, wait_for_head: bool) -> None:
    """Append encoded JPEGs in frame order. One sequential write, no extra copy."""
    while pending:
        fut = pending[0]
        if not fut.done() and not wait_for_head:
            break
        frame_nr, encoded = fut.result()
        offset = handle.tell()
        handle.write(encoded)
        index.append((frame_nr, offset, int(encoded.nbytes)))
        pending.popleft()
        wait_for_head = False


def _remove_stale_partials(final_path: str) -> None:
    """Drop leftover temp bundles from an interrupted run when nothing holds them."""
    parent = Path(final_path).parent
    name = Path(final_path).name
    for path in parent.glob(f"{name}.*.partial"):
        try:
            path.unlink()
        except OSError:
            pass
    legacy = Path(final_path + ".partial")
    try:
        legacy.unlink()
    except OSError:
        pass


def _close_cached_bundle(path: str) -> None:
    with _bundle_cache_lock:
        bundle = _bundle_cache.pop(path, None)
    if bundle is not None:
        bundle.close()


def _publish_bundle(src: str, dst: str) -> None:
    """Move a finished bundle into place.

    Windows often keeps a new file open for a moment (Defender, the search
    indexer, the viewer). Renaming fails while that handle is open, so retry,
    then copy the bytes into the final path if the temp file still cannot be renamed.
    """
    _close_cached_bundle(dst)
    last_error: PermissionError | None = None
    delay = 0.05
    for _attempt in range(12):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(delay)
            delay = min(delay * 1.5, 0.4)
    try:
        shutil.copyfile(src, dst)
    except OSError as exc:
        raise PermissionError(
            f"Could not publish frame bundle {dst}. Another program still has the new file open."
        ) from exc
    try:
        os.remove(src)
    except OSError:
        pass
    if last_error is not None and not os.path.isfile(dst):
        raise last_error


def _finish_frame_bundle(handle, index: list[tuple[int, int, int]]) -> None:
    handle.flush()
    index_offset = handle.tell()
    for frame_nr, offset, length in index:
        handle.write(_BUNDLE_ENTRY.pack(frame_nr, offset, length))
    handle.flush()
    handle.seek(0)
    handle.write(_BUNDLE_HEADER.pack(_BUNDLE_MAGIC, 1, len(index), index_offset))
    handle.flush()


def resolve_extract_parallelism(
    n_videos: int,
    jobs: int | None,
    write_workers: int | None,
) -> tuple[int, int]:
    """Pick process count and per-video encode threads.

    One video at a time is the default. A single decode already runs near the
    speed of this machine, and several matches writing at once fill the disk
    cache and then stall. Pass ``jobs`` to overlap videos anyway.
    """
    cpus = os.cpu_count() or 1
    if n_videos <= 0:
        return 1, 1
    if jobs is None or jobs <= 0:
        resolved_jobs = 1
    else:
        resolved_jobs = max(1, min(n_videos, jobs))
    if write_workers is None or write_workers <= 0:
        resolved_workers = 8 if resolved_jobs == 1 else max(1, cpus // resolved_jobs)
    else:
        resolved_workers = max(1, write_workers)
    return resolved_jobs, resolved_workers


def _init_extract_progress(lock) -> None:
    tqdm.set_lock(lock)


def _extract_one_video(task: tuple[VideoRecord, dict]) -> str:
    record, kwargs = task
    label = record.video_id or Path(record.video_path).stem
    kwargs = dict(kwargs)
    opencv_threads = kwargs.pop("opencv_threads", None)
    if opencv_threads:
        cv2.setNumThreads(int(opencv_threads))
    show_progress = kwargs.get("show_progress", True)
    if not show_progress:
        print(f"extracting {label}", flush=True)
    started = time.perf_counter()
    saved = record.extract_frames(**kwargs)
    elapsed = time.perf_counter() - started
    message = f"done {label} frames={saved} elapsed={elapsed:.0f}s"
    if show_progress:
        tqdm.write(message)
    else:
        print(message, flush=True)
    return label


def extract_dataset_frames(
    records: list[VideoRecord],
    *,
    stride: int = 2,
    target_width: int = 1280,
    target_height: int = 720,
    radius_seconds: int | None = None,
    save_all: bool = False,
    jobs: int | None = None,
    write_workers: int | None = None,
) -> None:
    """Extract frames for every video.

    Each match is written as one sequential file. Videos are extracted one at
    a time unless ``jobs`` is set.
    """
    if not records:
        print("No videos to extract.", flush=True)
        return
    pending: list[VideoRecord] = []
    for record in records:
        label = record.video_id or Path(record.video_path).stem
        if _bundle_is_complete(record.bundle_path):
            print(f"skip {label} (bundle exists)", flush=True)
            continue
        pending.append(record)
    if not pending:
        print("Every video already has a frame bundle.", flush=True)
        return
    resolved_jobs, resolved_workers = resolve_extract_parallelism(
        len(pending), jobs, write_workers
    )
    kwargs = {
        "stride": stride,
        "target_width": target_width,
        "target_height": target_height,
        "radius_seconds": radius_seconds,
        "save_all": save_all,
        "write_workers": resolved_workers,
        "show_progress": True,
    }
    if resolved_jobs > 1:
        kwargs["opencv_threads"] = 1
    process_word = "process" if resolved_jobs == 1 else "processes"
    thread_word = "thread" if resolved_workers == 1 else "threads"
    print(
        f"Extracting {len(pending)} videos on {resolved_jobs} {process_word} "
        f"({resolved_workers} resize {thread_word} each)",
        flush=True,
    )
    tasks = [
        (record, {**kwargs, "progress_position": index})
        for index, record in enumerate(pending)
    ]
    if resolved_jobs == 1:
        for task in tasks:
            _extract_one_video(task)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=resolved_jobs,
        mp_context=context,
        initializer=_init_extract_progress,
        initargs=(context.RLock(),),
    ) as pool:
        for _label in pool.map(_extract_one_video, tasks, chunksize=1):
            pass


def build_clips(
    records: Iterable[VideoRecord],
    clip_frames_count: int,
    overlap: int,
    accepted_gap: int = 2,
) -> list[VideoClip]:
    clips: list[VideoClip] = []
    for record in records:
        for continuous_clip in record.get_clips(accepted_gap=accepted_gap):
            clips.extend(continuous_clip.split(clip_frames_count, overlap))
    return clips
