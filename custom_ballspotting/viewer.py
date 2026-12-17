"""Local frame viewer for spotted actions on a frame timeline."""

from __future__ import annotations

import csv
import json
import os
import socket
import socketserver
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlparse

from custom_ballspotting.actions import Action
from custom_ballspotting.data import FRAME_BUNDLE_SUFFIX, open_frame_bundle, read_bundle_index

# Timeline and confidence-bar abbreviations. First-letter initials collide
# (corner/clearance, shot/save/substitution, block/background).
_SHORT_NAMES: dict[str, str] = {
    "background": "bg",
    "in_play_background": "ip",
    "dead_ball_background": "db",
    Action.PASS.value: "ps",
    Action.PASS_RECEIVED.value: "pr",
    Action.FREE_KICK.value: "fk",
    Action.GOAL_KICK.value: "gk",
    Action.CORNER.value: "cr",
    Action.THROW_IN.value: "ti",
    Action.RECOVERY.value: "rc",
    Action.TACKLE.value: "tk",
    Action.INTERCEPTION.value: "in",
    Action.BALL_OUT_OF_PLAY_CLEAR.value: "bc",
    Action.BALL_OUT_OF_PLAY_DISTANT.value: "bd",
    Action.CLEARANCE.value: "cl",
    Action.TAKE_ON.value: "to",
    Action.SUBSTITUTION.value: "su",
    Action.BLOCK.value: "bl",
    Action.AERIAL_DUEL.value: "ad",
    Action.SHOT.value: "sh",
    Action.SAVE.value: "sv",
    Action.FOUL.value: "fl",
    Action.GOAL.value: "gl",
}
_missing_shorts = [action.value for action in Action if action.value not in _SHORT_NAMES]
if _missing_shorts:
    raise RuntimeError(f"viewer short names missing Action values: {_missing_shorts}")

def _page() -> bytes:
    return Path(__file__).with_name("viewer.html").read_bytes()


def frames_dir_for(video_path: str) -> Path:
    """Directory of ``0.jpg``, ``1.jpg``, … written beside the source video."""
    video = Path(video_path)
    return video.parent / f".frames_{video.name}"


def frame_bundle_for(video_path: str) -> Path:
    """Single-file frame bundle written beside the source video."""
    return Path(str(frames_dir_for(video_path)) + FRAME_BUNDLE_SUFFIX)


def saved_frame_numbers(frames_dir: Path, bundle: Path | None = None) -> list[int]:
    """Frame numbers that have a JPEG. Stride extraction does not store every number."""
    if bundle is not None and bundle.is_file():
        numbers = [int(frame_nr) for frame_nr, _offset, _length in read_bundle_index(str(bundle))]
        if not numbers:
            raise FileNotFoundError(f"No frames in {bundle}")
        numbers.sort()
        return numbers
    if not frames_dir.is_dir():
        raise FileNotFoundError(
            f"Extracted frames not found at {frames_dir}. "
            "Run inference (it extracts every frame) before opening the viewer."
        )
    numbers = [int(path.stem) for path in frames_dir.glob("*.jpg") if path.stem.isdigit()]
    if not numbers:
        raise FileNotFoundError(f"No frame images in {frames_dir}")
    numbers.sort()
    return numbers


def _contiguous(numbers: list[int]) -> bool:
    if not numbers or numbers[0] != 0:
        return False
    return all(right == left + 1 for left, right in zip(numbers, numbers[1:]))


def review_payload(predictions_path: str) -> tuple[dict, Path, Path | None]:
    """Load a predictions JSON and the extracted frames for its video."""
    with open(predictions_path, encoding="utf-8") as handle:
        document = json.load(handle)
    video_path = document.get("video_path")
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Prediction file has no readable video_path: {video_path!r}"
        )
    frames_dir = frames_dir_for(video_path)
    bundle = frame_bundle_for(video_path)
    bundle_path = bundle if bundle.is_file() else None
    numbers = saved_frame_numbers(frames_dir, bundle_path)
    count = numbers[-1] + 1
    contiguous = _contiguous(numbers)
    fps = float(document.get("fps") or 25.0)
    events = []
    for prediction in document.get("predictions") or []:
        position_ms = int(prediction["position"])
        frame = int(round(position_ms / 1000.0 * fps))
        label = prediction.get("label", "")
        events.append(
            {
                "label": label,
                "short": _short_name(label),
                "team": prediction.get("team") or "",
                "frame": frame,
                "position_ms": position_ms,
                "time": frame / fps,
                "confidence": prediction.get("confidence"),
            }
        )
    payload = {
        "fps": fps,
        "video_path": video_path,
        "frame_count": count,
        "saved_frames": len(numbers),
        "events": events,
        "frame_confidences": frame_confidence_table(predictions_path),
    }
    if not contiguous:
        payload["frame_numbers"] = numbers
    payload["view_token"] = _view_token(video_path, bundle_path, frames_dir)
    return payload, frames_dir, bundle_path


def _view_token(video_path: str, bundle: Path | None, frames_dir: Path) -> str:
    """Changes when the clip or its saved frames change, so the browser cannot reuse another video."""
    source = bundle if bundle is not None and bundle.is_file() else frames_dir
    try:
        stamp = source.stat().st_mtime_ns
    except OSError:
        stamp = 0
    return f"{Path(video_path).stem}-{stamp}"


def _bare_cell(text: str) -> str:
    value = str(text).strip()
    while value.startswith("[") and value.endswith("]") and len(value) >= 2:
        value = value[1:-1].strip()
    return value


def _short_name(label: str) -> str:
    known = _SHORT_NAMES.get(label)
    if known:
        return known
    return "".join(part[0] for part in label.split("_") if part)


def frame_confidence_table(predictions_path: str) -> dict:
    """Per-frame action confidences, including background, keyed by frame number."""
    csv_path = Path(predictions_path).with_name(
        Path(predictions_path).stem + ".frame_confidences.csv"
    )
    if not csv_path.is_file():
        return {"labels": [], "shorts": [], "rows": {}}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        skip = {"frame", "position_ms", "spotted_action"}
        labels = [name for name in (reader.fieldnames or []) if name not in skip]
        rows: dict[str, list[float]] = {}
        for row in reader:
            if not row.get("frame"):
                continue
            rows[_bare_cell(row["frame"])] = [float(_bare_cell(row[name])) for name in labels]
    return {"labels": labels, "shorts": [_short_name(label) for label in labels], "rows": rows}


def serve_predictions(predictions_path: str, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the spotting viewer until the process is stopped."""
    payload, frames_dir, bundle_path = review_payload(predictions_path)
    body = json.dumps(payload).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", _page())
                return
            if path == "/api/predictions":
                self._send(200, "application/json", body)
                return
            frame_bytes = self._frame_bytes(path)
            if frame_bytes is not None:
                self._send(200, "image/jpeg", frame_bytes, cache=True)
                return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

        def _frame_bytes(self, path: str) -> bytes | None:
            prefix = "/frame/"
            if not path.startswith(prefix) or not path.endswith(".jpg"):
                return None
            stem = path[len(prefix):-4]
            if not stem.isdigit():
                return None
            frame_nr = int(stem)
            if bundle_path is not None:
                try:
                    return open_frame_bundle(str(bundle_path)).read_jpeg(frame_nr)
                except KeyError:
                    return None
            file_path = frames_dir / f"{frame_nr}.jpg"
            if not file_path.is_file():
                return None
            return file_path.read_bytes()

        def _send(self, status: int, content_type: str, data: bytes, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if cache:
                self.send_header("Cache-Control", "private, max-age=86400")
            else:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

    class ViewerServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self) -> None:
            # Do not share the port. A second viewer on the same port was
            # accepting connections for the older, unfiltered spots.
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            socketserver.TCPServer.server_bind(self)
            host, port = self.socket.getsockname()[:2]
            self.server_name = socket.getfqdn(host)
            self.server_port = port

    server = ViewerServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/?v={quote(payload['view_token'])}"
    print(f"Action spotting viewer at {url}")
    frame_store = bundle_path if bundle_path is not None else frames_dir
    skipped = payload["frame_count"] - payload["saved_frames"]
    print(f"Frames: {frame_store} ({payload['saved_frames']} saved, {skipped} skipped)")
    print(f"Spotted actions: {len(payload['events'])}")
    if open_browser:
        webbrowser.open(url, new=1)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
