"""Interactive tool for labeling contact frames by stepping through a video.

Frames are read from a JPEG cache (exact, fast random access). Under the frame, an audio
strip shows the transient envelope around the current frame (hits are sharp spikes), and a
timeline shows the whole video with existing labels. Labels are saved after every change.

Ball mode (D6): on a labeled contact frame, a left click marks the ball's position (saved to
a separate CSV in full-resolution pixels), ``o`` marks the ball as not visible, and ``n``/``p``
jump between contacts. A 3x magnifier follows the mouse to make the click precise.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import (
    BallPoint,
    ContactLabel,
    load_ball_points,
    load_labels,
    merge_adjacent,
    remove_nearest,
    save_ball_points,
    save_labels,
    set_ball_point,
    set_label,
)

TAG_KEYS = {ord("g"): "good", ord("c"): "close", ord("f"): "far", ord("u"): "unsure"}
TAG_COLORS = {
    "good": (80, 200, 80),
    "close": (0, 165, 255),
    "far": (220, 80, 220),
    "unsure": (160, 160, 160),
}
SMALL_STEP_KEYS = {ord("d"): 1, ord("a"): -1}  # frames
BIG_STEP_KEYS = {ord("D"): 1, ord("A"): -1}  # multiples of BIG_STEP_S
BIG_STEP_S = 1 / 3  # 10 frames at 30 fps, 40 at 120 fps
HELP = (
    "a/d: -/+1 frame  A/D: -/+1/3 s  ,/.: prev/next audio peak  space: play  "
    "g/c/f/u: label good/close/far/unsure  x: delete  q: quit\n"
    "ball: n/p: next/prev contact  left click: ball position  o: ball not visible"
)

AUDIO_STRIP_H = 100
TIMELINE_H = 24
AUDIO_HALF_WINDOW_S = 1.5  # seconds shown on each side of the current frame
DELETE_DISTANCE_S = 0.5  # x removes the nearest label within this time
INFO_H = 62
MAGNIFY = 3
MAGNIFIER_SIDE = 240  # pixels on screen


@dataclass
class LabelingSession:
    video_name: str
    frames_dir: Path
    times_s: np.ndarray  # per-frame time, seconds from the first frame
    envelope: np.ndarray  # per-frame audio transient envelope
    peaks: np.ndarray  # candidate hit frames from the audio
    csv_path: Path
    labels: list[ContactLabel] = field(default_factory=list)
    index: int = 0
    playing: bool = False
    ball_csv_path: Path | None = None
    full_width: int = 0  # video width in pixels; ball points are stored at this scale
    balls: list[BallPoint] = field(default_factory=list)
    mouse: tuple[int, int] | None = None  # last mouse position over the frame

    @property
    def num_frames(self) -> int:
        return len(self.times_s)

    def video_labels(self) -> list[ContactLabel]:
        return [lb for lb in self.labels if lb.video == self.video_name]

    def frames_in(self, seconds: float) -> int:
        """Number of frames covering ``seconds`` (at least 1), from the median frame step.

        Windows and steps are defined in time so the tool behaves the same at 30, 120 and
        240 fps.
        """
        step = float(np.median(np.diff(self.times_s))) if self.num_frames > 1 else 1 / 30
        return max(round(seconds / step), 1)

    def seek(self, index: int) -> None:
        self.index = int(np.clip(index, 0, self.num_frames - 1))

    def contact_frames(self) -> list[int]:
        """Labeled contacts of this video, one per contact (D14: earliest of a pair)."""
        return [lb.frame for lb in merge_adjacent(self.video_labels())]

    def ball_at(self, frame: int) -> BallPoint | None:
        return next(
            (b for b in self.balls if b.video == self.video_name and b.frame == frame), None
        )


def next_contact(frames: list[int], index: int, direction: int) -> int:
    """First contact frame strictly after (direction > 0) or before ``index``; else ``index``."""
    later = [f for f in frames if (f > index if direction > 0 else f < index)]
    if not later:
        return index
    return min(later) if direction > 0 else max(later)


def next_peak(peaks: np.ndarray, index: int, direction: int) -> int:
    """First audio peak strictly after (direction > 0) or before ``index``; else ``index``."""
    candidates = peaks[peaks > index] if direction > 0 else peaks[peaks < index][::-1]
    return int(candidates[0]) if len(candidates) else index


def _draw_audio_strip(s: LabelingSession, width: int) -> np.ndarray:
    strip = np.zeros((AUDIO_STRIP_H, width, 3), np.uint8)
    scale = np.percentile(s.envelope, 99.5) + 1e-9
    half = s.frames_in(AUDIO_HALF_WINDOW_S)
    px_per_frame = width / (2 * half + 1)
    peak_set = set(s.peaks.tolist())
    tags = {lb.frame: lb.tag for lb in s.video_labels()}
    for offset in range(-half, half + 1):
        i = s.index + offset
        if not 0 <= i < s.num_frames:
            continue
        x0 = int((offset + half) * px_per_frame)
        x1 = max(int((offset + half + 1) * px_per_frame) - 1, x0)
        h = int(min(s.envelope[i] / scale, 1.0) * (AUDIO_STRIP_H - 10))
        color = (0, 220, 255) if i in peak_set else (180, 180, 180)
        cv2.rectangle(strip, (x0, AUDIO_STRIP_H - h), (x1, AUDIO_STRIP_H - 1), color, -1)
        if i in tags:
            cv2.rectangle(strip, (x0, 0), (x1, 6), TAG_COLORS[tags[i]], -1)
    center = int((half + 0.5) * px_per_frame)
    cv2.line(strip, (center, 0), (center, AUDIO_STRIP_H), (0, 0, 255), 1)
    return strip


def _draw_timeline(s: LabelingSession, width: int) -> np.ndarray:
    bar = np.full((TIMELINE_H, width, 3), 50, np.uint8)
    for lb in s.video_labels():
        x = int(lb.frame / s.num_frames * width)
        cv2.line(bar, (x, 0), (x, TIMELINE_H), TAG_COLORS[lb.tag], 2)
    x = int(s.index / s.num_frames * width)
    cv2.line(bar, (x, 0), (x, TIMELINE_H), (255, 255, 255), 1)
    return bar


def display_scale(s: LabelingSession, display_width: int) -> float:
    """Full-resolution pixels per displayed pixel (the cache is downscaled)."""
    return s.full_width / display_width if s.full_width else 1.0


def _draw_magnifier(frame: np.ndarray, center: tuple[int, int]) -> None:
    """Paste a MAGNIFY x view around ``center`` into a top corner, with a cross.

    The corner is on the side away from the mouse, so the magnifier never covers the ball.
    """
    half = MAGNIFIER_SIDE // (2 * MAGNIFY)
    h, w = frame.shape[:2]
    x, y = center
    x0, y0 = min(max(x - half, 0), w - 2 * half), min(max(y - half, 0), h - 2 * half)
    patch = frame[y0 : y0 + 2 * half, x0 : x0 + 2 * half].copy()
    zoomed = cv2.resize(patch, (MAGNIFIER_SIDE, MAGNIFIER_SIDE), interpolation=cv2.INTER_NEAREST)
    cx, cy = (x - x0) * MAGNIFY, (y - y0) * MAGNIFY
    cv2.line(zoomed, (cx - 12, cy), (cx + 12, cy), (0, 0, 255), 1)
    cv2.line(zoomed, (cx, cy - 12), (cx, cy + 12), (0, 0, 255), 1)
    top = INFO_H + 4
    left = 4 if x > w // 2 else w - MAGNIFIER_SIDE - 4
    frame[top : top + MAGNIFIER_SIDE, left : left + MAGNIFIER_SIDE] = zoomed


def render(s: LabelingSession) -> np.ndarray:
    """Frame with an info line, the audio strip and the timeline stacked below it."""
    frame = cv2.imread(str(s.frames_dir / f"{s.index:06d}.jpg"))
    width = frame.shape[1]
    tag = next((lb.tag for lb in s.video_labels() if lb.frame == s.index), "")
    info = f"{s.video_name}  frame {s.index}/{s.num_frames - 1}  t={s.times_s[s.index]:.3f}s"
    info += f"  [{tag}]" if tag else ""
    ball = s.ball_at(s.index)
    if ball is not None and ball.visible:
        scale = display_scale(s, width)
        center = (round(ball.x / scale), round(ball.y / scale))
        cv2.circle(frame, center, 9, (0, 0, 255), 1, cv2.LINE_AA)
    elif ball is not None:
        info += "  [ball not visible]"
    contacts = s.contact_frames()
    n_balls = sum(s.ball_at(f) is not None for f in contacts)
    status = f"{len(s.video_labels())} labels   balls {n_balls}/{len(contacts)}   h: help"
    if tag and s.mouse is not None and s.mouse[1] >= INFO_H:
        _draw_magnifier(frame, s.mouse)
    cv2.rectangle(frame, (0, 0), (width, INFO_H), (0, 0, 0), -1)
    for text, y in ((info, 26), (status, 52)):
        cv2.putText(
            frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA
        )
    return np.vstack([frame, _draw_audio_strip(s, width), _draw_timeline(s, width)])


def _label_current(s: LabelingSession, tag: str) -> None:
    label = ContactLabel(s.video_name, s.index, float(s.times_s[s.index]), tag)
    s.labels = set_label(s.labels, label)
    save_labels(s.csv_path, s.labels)
    print(f"labeled frame {s.index} ({label.time_s:.3f}s) as {tag}")


def handle_key(s: LabelingSession, key: int) -> bool:
    """Apply one key press. Returns False when the user wants to quit."""
    if key in (ord("q"), 27):
        return False
    if key in SMALL_STEP_KEYS:
        s.playing = False
        s.seek(s.index + SMALL_STEP_KEYS[key])
    elif key in BIG_STEP_KEYS:
        s.playing = False
        s.seek(s.index + BIG_STEP_KEYS[key] * s.frames_in(BIG_STEP_S))
    elif key in (ord(","), ord(".")):
        s.playing = False
        s.seek(next_peak(s.peaks, s.index, 1 if key == ord(".") else -1))
    elif key == ord(" "):
        s.playing = not s.playing
    elif key in TAG_KEYS:
        s.playing = False
        _label_current(s, TAG_KEYS[key])
    elif key == ord("x"):
        before = len(s.labels)
        max_distance = s.frames_in(DELETE_DISTANCE_S)
        s.labels = remove_nearest(s.labels, s.video_name, s.index, max_distance)
        if len(s.labels) < before:
            save_labels(s.csv_path, s.labels)
            print(f"removed the label nearest to frame {s.index}")
            _drop_orphan_balls(s)
    elif key in (ord("n"), ord("p")):
        s.playing = False
        s.seek(next_contact(s.contact_frames(), s.index, 1 if key == ord("n") else -1))
    elif key == ord("o"):
        _set_ball(s, math.nan, math.nan)
    elif key == ord("h"):
        print(HELP)
    return True


def _set_ball(s: LabelingSession, x: float, y: float) -> None:
    """Store the ball position (full-resolution pixels; NaN: not visible) at this frame."""
    if s.ball_csv_path is None:
        return
    if s.index not in {lb.frame for lb in s.video_labels()}:
        print(f"frame {s.index} is not a labeled contact: label it first (or press n)")
        return
    s.balls = set_ball_point(s.balls, BallPoint(s.video_name, s.index, x, y))
    save_ball_points(s.ball_csv_path, s.balls)
    where = f"at ({x:.0f}, {y:.0f})" if not math.isnan(x) else "not visible"
    print(f"ball at frame {s.index}: {where}")


def _drop_orphan_balls(s: LabelingSession) -> None:
    """Remove ball points whose contact label was deleted."""
    if s.ball_csv_path is None:
        return
    frames = {lb.frame for lb in s.video_labels()}
    kept = [b for b in s.balls if b.video != s.video_name or b.frame in frames]
    if len(kept) < len(s.balls):
        s.balls = kept
        save_ball_points(s.ball_csv_path, s.balls)


def _on_mouse(event: int, x: int, y: int, _flags: int, s: LabelingSession) -> None:
    """Click the frame to mark the ball, the audio strip to jump within it, or the timeline
    to jump anywhere."""
    frame_h, width = cv2.imread(str(s.frames_dir / "000000.jpg")).shape[:2]
    if event == cv2.EVENT_MOUSEMOVE:
        s.mouse = (x, y) if y < frame_h else None
        return
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if INFO_H <= y < frame_h:
        scale = display_scale(s, width)
        _set_ball(s, x * scale, y * scale)
    elif frame_h <= y < frame_h + AUDIO_STRIP_H:
        half = s.frames_in(AUDIO_HALF_WINDOW_S)
        px_per_frame = width / (2 * half + 1)
        s.seek(s.index + int(x / px_per_frame) - half)
    elif y >= frame_h + AUDIO_STRIP_H:
        s.seek(int(x / width * s.num_frames))
    s.playing = False


def run(s: LabelingSession, fps: float) -> None:
    """Open the window and process keys until the user quits."""
    s.labels = load_labels(s.csv_path)
    if s.ball_csv_path is not None:
        s.balls = load_ball_points(s.ball_csv_path)
    window = "label contact frames"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, _on_mouse, s)
    print(HELP)
    delay_ms = max(int(1000 / fps), 1)
    while True:
        cv2.imshow(window, render(s))
        key = cv2.waitKey(delay_ms if s.playing else 30)
        if key != -1 and not handle_key(s, key & 0xFF):
            break
        if s.playing:
            s.seek(s.index + 1)
            s.playing = s.index < s.num_frames - 1
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
