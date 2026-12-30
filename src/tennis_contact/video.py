"""Video probing and frame decoding.

All decoding goes through ffmpeg so that every part of the pipeline sees the same frames:
the same rotation (iPhone videos carry a rotation flag), the same frame count, and the same
frame indices. Frame index ``i`` always means the i-th decoded frame in presentation order.
"""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int  # after applying rotation
    height: int  # after applying rotation
    rotation: int  # degrees, from the container's display matrix
    num_frames: int
    duration_s: float
    nominal_fps: float  # what the container claims (r_frame_rate)
    measured_fps: float  # from frame timestamps: (num_frames - 1) / (last_pts - first_pts)
    has_audio: bool

    @property
    def is_variable_frame_rate(self) -> bool:
        return abs(self.nominal_fps - self.measured_fps) > 0.5


def _run_ffprobe(args: list[str]) -> str:
    cmd = ["ffprobe", "-v", "error", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def frame_times(path: Path) -> np.ndarray:
    """Presentation timestamps (seconds) of every video frame, in display order.

    Read from packets, so nothing is decoded and this is fast even for long videos. A video trimmed
    without re-encoding keeps hidden frames before its start; players and ffmpeg skip them
    (packet flag "D", discard), so they must not be counted.
    """
    entries = "packet=pts_time,flags"
    out = _run_ffprobe(
        ["-select_streams", "v:0", "-show_entries", entries, "-of", "csv=p=0", str(path)]
    )
    packets = [line.split(",")[:2] for line in out.split()]
    times = [float(time) for time, flags in packets if time != "N/A" and "D" not in flags]
    return np.sort(np.asarray(times, dtype=np.float64))


def probe_video(path: Path) -> VideoInfo:
    """Read basic properties of a video file with ffprobe."""
    meta = json.loads(_run_ffprobe(["-show_streams", "-show_format", "-of", "json", str(path)]))
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in meta["streams"])

    rotation = 0
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = int(side["rotation"])
    width, height = int(video["width"]), int(video["height"])
    if abs(rotation) % 180 == 90:
        width, height = height, width

    times = frame_times(path)
    span = times[-1] - times[0] if len(times) > 1 else 0.0
    measured_fps = (len(times) - 1) / span if span > 0 else 0.0

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        rotation=rotation,
        num_frames=len(times),
        duration_s=float(meta["format"]["duration"]),
        nominal_fps=float(Fraction(video["r_frame_rate"])),
        measured_fps=measured_fps,
        has_audio=has_audio,
    )


def scaled_size(width: int, height: int, target_width: int | None) -> tuple[int, int]:
    """Output size when resizing to ``target_width``, keeping aspect ratio and even sides."""
    if target_width is None or target_width >= width:
        return width, height
    new_height = round(height * target_width / width / 2) * 2
    return target_width, new_height


def iter_frames(path: Path, target_width: int | None = None, step: int = 1) -> Iterator[np.ndarray]:
    """Yield every ``step``-th frame as a BGR uint8 array (rotation applied), in display order.

    Frames are streamed from an ffmpeg subprocess, so memory use is one frame at a time.
    """
    info = probe_video(path)
    width, height = scaled_size(info.width, info.height, target_width)
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-fps_mode", "passthrough",  # never duplicate or drop frames
        "-vf", f"{_every(step)}scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    # fmt: on
    yield from _decode(cmd, width, height)


def _every(step: int) -> str:
    """Start of an ffmpeg filter that drops the other frames before they are converted."""
    return f"select=not(mod(n\\,{step}))," if step > 1 else ""


def _decode(cmd: list[str], width: int, height: int) -> Iterator[np.ndarray]:
    """Run an ffmpeg command that writes raw BGR frames to stdout, and yield them."""
    frame_bytes = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
        finally:
            # Stop ffmpeg before the pipe closes, so stopping early (consumer breaks out of
            # the loop) does not make ffmpeg print a "Broken pipe" error. kill() only sends
            # the signal; wait() makes sure ffmpeg is gone before the pipe is closed.
            proc.kill()
            proc.wait()


def duration(path: Path) -> float | None:
    """Length in seconds from the file header, or None if the file cannot be read."""
    try:
        return float(
            _run_ffprobe(["-show_entries", "format=duration", "-of", "csv=p=0", str(path)])
        )
    except (subprocess.CalledProcessError, ValueError):
        return None


def first_frame(path: Path, width: int = 960, start_s: float = 0.0) -> np.ndarray | None:
    """A small picture (BGR) of the video at ``start_s``, or None if it cannot be decoded."""
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-ss", str(start_s), "-i", str(path), "-frames:v", "1",
        "-vf", f"scale={width}:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "-",
    ]
    # fmt: on
    data = subprocess.run(cmd, capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None


def read_frames(path: Path, times: np.ndarray, first: int, count: int) -> list[np.ndarray]:
    """Decode ``count`` consecutive full-resolution frames starting at frame ``first``.

    Seeks instead of decoding from the start. ``times`` are the frame timestamps from
    ``frame_times``; seeking to half a frame before the wanted one makes the result
    independent of timestamp rounding.
    """
    return list(iter_window(probe_video(path), times, first, count))


def iter_window(
    info: VideoInfo, times: np.ndarray, first: int, count: int, step: int = 1
) -> Iterator[np.ndarray]:
    """``count`` frames from ``first`` on, every ``step``-th, one at a time to save memory."""
    seek = 0.0 if first == 0 else float(times[first - 1] + times[first]) / 2
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{seek:.6f}", "-i", str(info.path),
        "-fps_mode", "passthrough", "-vf", f"{_every(step)}null", "-frames:v", str(count),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    # fmt: on
    yield from _decode(cmd, info.width, info.height)


def extract_frames_to_jpeg(path: Path, out_dir: Path, target_width: int = 960) -> int:
    """Decode every frame to ``out_dir/000000.jpg, 000001.jpg, ...`` and return the count.

    Used as a random-access cache (e.g. for the labeling tool). Skipped if the cache already
    holds the expected number of frames.
    """
    info = probe_video(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(list(out_dir.glob("*.jpg"))) == info.num_frames:
        return info.num_frames

    width, height = scaled_size(info.width, info.height, target_width)
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-i", str(path),
        "-fps_mode", "passthrough",
        "-vf", f"scale={width}:{height}",
        "-q:v", "4", "-start_number", "0",
        str(out_dir / "%06d.jpg"),
    ]
    # fmt: on
    subprocess.run(cmd, check=True)
    count = len(list(out_dir.glob("*.jpg")))
    if count != info.num_frames:
        raise RuntimeError(f"Extracted {count} frames but the video has {info.num_frames}")
    return count


def make_contact_sheet(path: Path, out_path: Path, num_tiles: int = 12, cols: int = 4) -> None:
    """Save one image with ``num_tiles`` evenly spaced thumbnails of the video."""
    info = probe_video(path)
    rows = -(-num_tiles // cols)
    interval_s = max(info.duration_s / num_tiles, 1e-3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-i", str(path),
        "-vf", f"fps=1/{interval_s:.4f},scale=480:-2,tile={cols}x{rows}",
        "-frames:v", "1", str(out_path),
    ]
    # fmt: on
    subprocess.run(cmd, check=True)
