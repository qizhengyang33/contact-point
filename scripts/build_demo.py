"""Demo of the project: one forehand in slow motion, then a walk through the web page.

Usage:
    python scripts/capture_page.py    # pictures of the page, needed for the second part
    python scripts/build_demo.py data/raw/self_feed5.mov --shot 3

Takes the contact frame and the ball from output/example/example.pkl (build_example.py) and the
skeleton from output/<video>/pose.npz. Only for our own videos: the face is blurred in every frame.

Writes to output/demo/ (nothing is uploaded): demo.mp4 (everything), swing.gif (the forehand, for
the README), result.png (the result page, for the README) and swing_check.jpg with the head of
every single frame. Look at the check before showing the demo to anybody: the face must not be
recognizable in any tile, and nobody else may be in the clip.
"""

import argparse
import json
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tennis_contact.feedback import Reference, pro_zone_px
from tennis_contact.metrics import body_frame, smoothed_keypoints
from tennis_contact.pose import KP, PoseTrack
from tennis_contact.session import Session
from tennis_contact.video import frame_times, iter_window, probe_video
from tennis_contact.visualize import FACE_RADIUS, blur_face, draw_pose, draw_pro_zones

OUT = Path("output/demo")
BEFORE_S, AFTER_S = 0.75, 0.5  # part of the swing around the contact
FPS = 30  # of the demo; every frame of the Slo-mo original is shown, so 120 fps is 4x slower
FREEZE_S = 2.6  # how long the contact frame stands still
SIZE = (1280, 648)  # of the picture; the caption below makes it 1280 x 720
CAPTION_HEIGHT = 72
VIEW_WIDTH = 8.4  # part of the frame shown, in torso lengths
VIEW_LEFT = 2.3  # of it left of the hip
GIF_WIDTH, GIF_FPS = 640, 12
WHITE = (255, 255, 255)
HEAD_TILE = 110
PAGE_SCALE = 2  # of the pictures taken by capture_page.py
BACKGROUND = (17, 17, 17)
URL = "qizhengyang3-contact-point.hf.space"
THREADS = 4


def view(hip: np.ndarray, torso: float, width: int, height: int) -> tuple[slice, slice]:
    """Rows and columns around the player, down to the lower edge of the frame."""
    cols = min(round(VIEW_WIDTH * torso), width)
    rows = min(round(cols * SIZE[1] / SIZE[0]), height)
    left = min(max(round(hip[0] - VIEW_LEFT * torso), 0), width - cols)
    return slice(height - rows, height), slice(left, left + cols)


def with_caption(image: np.ndarray, text: str) -> np.ndarray:
    """The picture in its final size, with ``text`` in white on a dark bar below it."""
    small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    bar = Image.new("RGB", (SIZE[0], CAPTION_HEIGHT), BACKGROUND)
    font = ImageFont.load_default(size=30)
    middle = (SIZE[0] / 2, CAPTION_HEIGHT / 2)
    ImageDraw.Draw(bar).text(middle, text, font=font, fill="white", anchor="mm")
    return np.vstack([small, np.asarray(bar)[:, :, ::-1]])


def draw_path(image: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    """The way of the racket wrist so far."""
    out = image.copy()
    points = [wrist.round().astype(np.int32)]
    cv2.polylines(out, points, isClosed=False, color=WHITE, thickness=3, lineType=cv2.LINE_AA)
    return out


def card(lines: list[tuple[str, int]]) -> np.ndarray:
    """Dark picture with centered lines of text, each with its own size."""
    width, height = SIZE[0], SIZE[1] + CAPTION_HEIGHT
    picture = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(picture)
    y = (height - sum(1.7 * size for _, size in lines)) / 2
    for text, size in lines:
        font = ImageFont.load_default(size=size)
        draw.text((width / 2, y + 0.85 * size), text, font=font, fill="white", anchor="mm")
        y += 1.7 * size
    return np.asarray(picture)[:, :, ::-1]


def hold(frame: np.ndarray, seconds: float) -> list[np.ndarray]:
    return [frame] * round(seconds * FPS)


def scroll(page: np.ndarray, start: float, end: float, seconds: float, text: str) -> Iterator:
    """Move over a picture of a whole page, from ``start`` to ``end`` (0 = top, 1 = bottom)."""
    window = round(page.shape[1] * SIZE[1] / SIZE[0])
    for t in np.linspace(0, 1, max(round(seconds * FPS), 1)):
        eased = t * t * (3 - 2 * t)
        top = round((start + (end - start) * eased) * (page.shape[0] - window))
        yield with_caption(page[top : top + window], text)


def walk_through(folder: Path) -> Iterator[np.ndarray]:
    """The web page: start, the single forehands, the result."""
    page = {path.stem: cv2.imread(str(path)) for path in folder.glob("*.png")}
    text = "Web app: upload a phone video, or open the example"
    yield from hold(next(scroll(page["start"], 0, 0, 0, text)), 1.0)
    yield from scroll(page["start"], 0, 0.6, 0.8, text)
    x, y = (round(v) for v in json.loads((folder / "click.json").read_text()))
    cv2.circle(page["start"], (x, y), 22 * PAGE_SCALE, (48, 114, 244), 5 * PAGE_SCALE, cv2.LINE_AA)
    yield from hold(next(scroll(page["start"], 0.6, 0.6, 0, text)), 0.8)

    text = "Forehands are found automatically; check or correct each one"
    for name, seconds in [("forehand0", 1.8), ("forehand1", 0.8), ("forehand2", 0.8)]:
        yield from hold(next(scroll(page[name], 0.26, 0.26, 0, text)), seconds)

    text = "Result: your contact point against 243 forehands of 24 pros"
    yield from hold(next(scroll(page["result"], 0.1, 0.1, 0, text)), 2.0)
    yield from scroll(page["result"], 0.1, 0.42, 1.0, text)
    yield from hold(next(scroll(page["result"], 0.42, 0.42, 0, text)), 1.5)
    yield from scroll(page["result"], 0.42, 0.95, 1.2, text)
    yield from hold(next(scroll(page["result"], 0.95, 0.95, 0, text)), 3.0)


def encode(frames: Iterable[np.ndarray], path: Path) -> int:
    """Write BGR frames as an H.264 video that every browser can play; returns their number."""
    size = f"{SIZE[0]}x{SIZE[1] + CAPTION_HEIGHT}"
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    # fmt: on
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        for frame in frames:
            process.stdin.write(frame.tobytes())
            count += 1
    if process.returncode:
        raise RuntimeError("ffmpeg could not write the video")
    return count


def to_gif(video: Path, path: Path) -> None:
    """GIF with its own color palette, much cleaner than the default one."""
    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-2:flags=lanczos"
    palette = "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse"
    filters = f"{scale},{palette}=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", filters, str(path)], check=True
    )


def result_picture(page: np.ndarray) -> np.ndarray:
    """The result page without empty margins and without the buttons, for the README."""
    left, right, bottom = 310, 1690, 2170
    part = page[70:bottom, left:right]
    return cv2.resize(part, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)


def head_tile(image: np.ndarray, keypoints: np.ndarray, torso: float, frame: int) -> np.ndarray:
    """The blurred head, for checking by eye."""
    x, y = keypoints[:5].mean(axis=0)
    half = 2.2 * FACE_RADIUS * torso
    y0, y1, x0, x1 = (max(round(v), 0) for v in (y - half, y + half, x - half, x + half))
    tile = cv2.resize(image[y0:y1, x0:x1], (HEAD_TILE, HEAD_TILE))
    cv2.putText(tile, str(frame), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return tile


def grid(tiles: list[np.ndarray], cols: int = 15) -> np.ndarray:
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--shot", type=int, default=1, help="forehand of the example, from 1")
    args = parser.parse_args()

    session = Session.load(Path("output/example/example.pkl"))
    if session.player:
        parser.error(f"the example is footage of {session.player}, not our own")
    shot = session.shots[args.shot - 1]
    info = probe_video(args.video)
    raw_times = frame_times(args.video)
    times = raw_times - raw_times[0]
    track = PoseTrack.load(Path("output") / args.video.stem / "pose.npz")
    keypoints = smoothed_keypoints(track, times)
    body = body_frame(keypoints, times, shot.frame)
    span = [times[shot.frame] - BEFORE_S, times[shot.frame] + AFTER_S]
    first, stop = (int(i) for i in np.searchsorted(times, span))

    # From here on everything is in pixels of the part that is shown.
    rows, cols = view(body.hip, body.torso, info.width, info.height)
    corner = np.array([cols.start, rows.start])
    keypoints = keypoints - corner
    hip, ball = body.hip - corner, np.array(shot.ball) - corner
    images = [
        image[rows, cols].copy() for image in iter_window(info, raw_times, first, stop - first)
    ]
    slower = round(info.measured_fps / FPS)

    def render(frame: int) -> tuple[np.ndarray, np.ndarray]:
        """The picture with skeleton and caption, and the head to check."""
        clean = blur_face(images[frame - first], keypoints[frame], body.torso)
        drawn = draw_path(clean, keypoints[first : frame + 1, KP["right_wrist"]])
        shown = keypoints[frame].copy()
        shown[:5] = -100  # no dots on the blurred face
        drawn = draw_pose(drawn, shown, track.scores[frame])
        text = f"Pose estimation in every frame ({slower}x slower)"
        return with_caption(drawn, text), head_tile(clean, keypoints[frame], body.torso, frame)

    with ThreadPoolExecutor(THREADS) as pool:
        frames, heads = map(list, zip(*pool.map(render, range(first, stop)), strict=True))

    reference = Reference.load(Path("output/reference"))
    zones = [
        pro_zone_px((float(hip[0]), float(hip[1])), body.torso, reference.summary, low, high)
        for low, high in [(10, 90), (25, 75)]
    ]
    at = shot.frame - first
    clean = blur_face(images[at], keypoints[shot.frame], body.torso)
    result = draw_pro_zones(clean, zones, hip, ball, body.torso)
    text = "Contact frame found automatically.  Orange: the ball.  Blue: where pros meet it."
    frames[at + 1 : at + 1] = hold(with_caption(result, text), FREEZE_S)

    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "swing_check.jpg"), grid(heads))
    encode(frames, OUT / "swing.mp4")
    to_gif(OUT / "swing.mp4", OUT / "swing.gif")

    page = OUT / "page"
    cv2.imwrite(str(OUT / "result.png"), result_picture(cv2.imread(str(page / "result.png"))))
    title = card(
        [("Contact Point", 76), ("Where do you meet the ball, compared with the pros?", 32)]
    )
    end = card([("Try it", 56), (URL, 34)])
    count = encode(
        chain(hold(title, 2.2), frames, walk_through(page), hold(end, 2.5)), OUT / "demo.mp4"
    )
    for name in ("demo.mp4", "swing.gif", "result.png"):
        print(f"{(OUT / name).stat().st_size / 1e6:5.1f} MB  {OUT / name}")
    print(f"demo.mp4: {count / FPS:.0f} s. Now look at {OUT / 'swing_check.jpg'}")


if __name__ == "__main__":
    main()
