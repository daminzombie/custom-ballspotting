"""Local video player for spotted actions on a frame timeline."""

from __future__ import annotations

import csv
import json
import os
import socket
import socketserver
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from custom_ballspotting.actions import Action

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


def review_payload(predictions_path: str) -> tuple[dict, str]:
    """Load a predictions JSON and the video it names."""
    with open(predictions_path, encoding="utf-8") as handle:
        document = json.load(handle)
    video_path = document.get("video_path")
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Prediction file has no readable video_path: {video_path!r}"
        )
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
        "events": events,
        "frame_confidences": frame_confidence_table(predictions_path),
    }
    return payload, video_path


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
    payload, video_path = review_payload(predictions_path)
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
            if path == "/video":
                self._send_video(video_path)
                return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

        def _send(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_video(self, path: str) -> None:
            file_size = os.path.getsize(path)
            start, end = 0, file_size - 1
            range_header = self.headers.get("Range")
            status = 200
            if range_header and range_header.startswith("bytes="):
                spec = range_header.removeprefix("bytes=").split(",")[0].strip()
                left, _, right = spec.partition("-")
                if left:
                    start = int(left)
                if right:
                    end = int(right)
                if start > end or start >= file_size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()
            with open(path, "rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                    remaining -= len(chunk)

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
    url = f"http://127.0.0.1:{port}/"
    print(f"Action spotting viewer at {url}")
    print(f"Video: {video_path}")
    print(f"Spotted actions: {len(payload['events'])}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
