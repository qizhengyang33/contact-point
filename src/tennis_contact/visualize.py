"""Drawing keypoints on frames, writing the skeleton video, and the contact review sheet."""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import ContactLabel
from tennis_contact.pose import KP, SKELETON, PoseTrack
from tennis_contact.video import iter_frames, probe_video, scaled_size

MIN_SCORE = 0.3
FACE_RADIUS = 0.24  # blurred circle around the face, in torso lengths
FACE_BLUR = 0.05  # sigma of the blur, in torso lengths
COLOR_OK = (80, 220, 80)
COLOR_LOW = (140, 140, 140)  # keypoint below MIN_SCORE
COLOR_WRIST = (0, 0, 255)  # right (racket) wrist, our contact-point proxy


def draw_pose(
    image: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    """Draw the skeleton on a copy of ``image``. Keypoints are scaled by ``scale`` first."""
    out = image.copy()
    if np.isnan(keypoints).all():
        return out
    pts = keypoints * scale
    thickness = max(int(round(2 * image.shape[1] / 960)), 1)
    for a, b in SKELETON:
        ia, ib = KP[a], KP[b]
        ok = scores[ia] >= MIN_SCORE and scores[ib] >= MIN_SCORE
        p1, p2 = tuple(pts[ia].astype(int)), tuple(pts[ib].astype(int))
        cv2.line(out, p1, p2, COLOR_OK if ok else COLOR_LOW, thickness, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        color = COLOR_OK if scores[i] >= MIN_SCORE else COLOR_LOW
        cv2.circle(out, (int(x), int(y)), thickness + 2, color, -1, cv2.LINE_AA)
    wrist = pts[KP["right_wrist"]].astype(int)
    cv2.circle(out, tuple(wrist), thickness * 4, COLOR_WRIST, thickness, cv2.LINE_AA)
    return out


def write_skeleton_video(
    video: Path, track: PoseTrack, out_path: Path, labels: list[ContactLabel],
    width: int = 960, highlight_frames: int = 3,
) -> None:  # fmt: skip
    """Re-encode ``video`` at ``width`` with the skeleton drawn on every frame.

    Labeled contact frames (and ``highlight_frames`` on each side) get a banner.
    """
    info = probe_video(video)
    out_w, out_h = scaled_size(info.width, info.height, width)
    scale = out_w / info.width
    contact_tags = {lb.frame: lb.tag for lb in labels}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
        "-r", f"{info.measured_fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    # fmt: on
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for i, frame in enumerate(iter_frames(video, target_width=out_w)):
            if i >= track.num_frames:
                break
            image = draw_pose(frame, track.keypoints[i], track.scores[i], scale)
            near = [f for f in contact_tags if abs(f - i) <= highlight_frames]
            if near:
                text = "CONTACT" if i in contact_tags else f"contact {near[0] - i:+d}"
                text += f" ({contact_tags[near[0]]})"
                cv2.rectangle(image, (0, 0), (out_w, 40), (0, 0, 0), -1)
                cv2.putText(image, f"{i}  {text}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
            proc.stdin.write(image.tobytes())
        proc.stdin.close()


def crop_around(image: np.ndarray, box: np.ndarray, size: int = 360) -> np.ndarray:
    """Square crop centered on ``box`` (side = 1.3 x the box's longer side), resized."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = 0.65 * max(box[2] - box[0], box[3] - box[1])
    h, w = image.shape[:2]
    x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x2, y2 = int(min(cx + half, w)), int(min(cy + half, h))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size))


def contact_review_sheet(
    video: Path, track: PoseTrack, labels: list[ContactLabel], cols: int = 6
) -> np.ndarray:
    """Grid of crops around the hitter at each labeled contact frame, skeleton drawn.

    Used to check by eye whether the right wrist is where it should be at contact.
    """
    wanted = {lb.frame: lb for lb in labels}
    tiles = []
    for i, frame in enumerate(iter_frames(video)):
        if i > max(wanted, default=-1):
            break
        if i not in wanted or np.isnan(track.boxes[i]).any():
            continue
        tile = crop_around(draw_pose(frame, track.keypoints[i], track.scores[i]), track.boxes[i])
        wrist_score = track.scores[i, KP["right_wrist"]]
        caption = f"{i} {wanted[i].tag} wrist={wrist_score:.2f}"
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(tile, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)  # fmt: skip
        tiles.append(tile)
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])


COLOR_BODY = (255, 160, 0)  # hip midpoint, torso and reference lines
COLOR_BALL = (0, 230, 255)


def draw_contact_metrics(
    image: np.ndarray,
    hip: np.ndarray,
    shoulder: np.ndarray,
    point: np.ndarray,
    ball: np.ndarray | None = None,
) -> np.ndarray:
    """Draw what the metrics measure: the hip midpoint with a vertical and a horizontal
    reference line, the torso (the unit), and the horizontal (lateral) and vertical
    (height) offsets of the contact ``point`` from the hip. All in image pixels."""
    out = image.copy()
    t = max(int(round(2 * image.shape[1] / 960)), 1)
    h, w = out.shape[:2]
    hx, hy = int(hip[0]), int(hip[1])
    px, py = int(point[0]), int(point[1])
    cv2.line(out, (hx, 0), (hx, h), COLOR_BODY, 1, cv2.LINE_AA)
    cv2.line(out, (0, hy), (w, hy), COLOR_BODY, 1, cv2.LINE_AA)
    cv2.line(out, (hx, hy), tuple(shoulder.astype(int)), COLOR_BODY, t * 2, cv2.LINE_AA)
    cv2.circle(out, (hx, hy), t * 4, COLOR_BODY, -1, cv2.LINE_AA)
    cv2.arrowedLine(out, (hx, py), (px, py), COLOR_WRIST, t, cv2.LINE_AA, tipLength=0.05)
    cv2.arrowedLine(out, (px, hy), (px, py), COLOR_WRIST, t, cv2.LINE_AA, tipLength=0.05)
    if ball is not None:
        cv2.circle(out, tuple(ball.astype(int)), t * 6, COLOR_BALL, t, cv2.LINE_AA)
    return out


# Reference scatter (M4). Colors: categorical slots 1-2 of the dataviz default palette (blue,
# orange; validated for scatter), text and grid in neutral inks, white surface. BGR order.
SCATTER_COLORS = [(224, 125, 37), (48, 114, 244)]  # #257de0, #f47230
INK = (25, 25, 25)  # #191919
INK_SECONDARY = (102, 102, 102)  # #666666
GRID = (230, 230, 230)


def reference_scatter(
    series: list[tuple[str, np.ndarray]],
    box: tuple[float, float, float, float] | None = None,
    size: tuple[int, int] = (900, 700),
    step: float = 0.5,
) -> np.ndarray:
    """Scatter of contact points (lateral on x, height on y), one color per series.

    ``series`` is a list of (legend label, (n, 2) array of lateral, height); at most two
    series. ``box`` = (lateral p25, lateral p75, height p25, height p75) draws the middle
    50% of the first series as a rectangle.
    """
    width, height = size
    left, right, top, bottom = 90, 30, 60, 70
    pts = np.vstack([p for _, p in series])
    x0, x1 = np.floor(pts[:, 0].min() / step) * step, np.ceil(pts[:, 0].max() / step) * step
    y0, y1 = np.floor(pts[:, 1].min() / step) * step, np.ceil(pts[:, 1].max() / step) * step

    def to_px(lat: float, hgt: float) -> tuple[int, int]:
        px = left + (lat - x0) / (x1 - x0) * (width - left - right)
        py = height - bottom - (hgt - y0) / (y1 - y0) * (height - top - bottom)
        return int(round(px)), int(round(py))

    img = np.full((height, width, 3), 255, np.uint8)
    font, aa = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA
    for v in np.arange(x0, x1 + 1e-9, step):
        p = to_px(v, y0)
        cv2.line(img, (p[0], top), (p[0], height - bottom), GRID, 1, aa)
        cv2.putText(img, f"{v:.1f}", (p[0] - 14, height - bottom + 22), font, 0.5,
                    INK_SECONDARY, 1, aa)  # fmt: skip
    for v in np.arange(y0, y1 + 1e-9, step):
        p = to_px(x0, v)
        cv2.line(img, (left, p[1]), (width - right, p[1]), GRID, 1, aa)
        cv2.putText(img, f"{v:.1f}", (left - 45, p[1] + 5), font, 0.5, INK_SECONDARY, 1, aa)
    cv2.putText(img, "lateral: ball right of hip (torso lengths)", (left, height - 18),
                font, 0.55, INK, 1, aa)  # fmt: skip
    cv2.putText(img, "height: ball above hip (torso lengths)", (left - 70, top - 30),
                font, 0.55, INK, 1, aa)  # fmt: skip

    if box is not None:
        a, b = to_px(box[0], box[3]), to_px(box[1], box[2])
        cv2.rectangle(img, a, b, INK_SECONDARY, 1, aa)
        cv2.putText(img, "pro middle 50%", (a[0] + 4, a[1] - 6), font, 0.45,
                    INK_SECONDARY, 1, aa)  # fmt: skip
    for k, (label, points) in enumerate(series):
        color = SCATTER_COLORS[k]
        for lat, hgt in points:
            p = to_px(lat, hgt)
            cv2.circle(img, p, 7, (255, 255, 255), -1, aa)  # 2 px surface ring
            cv2.circle(img, p, 5, color, -1, aa)
        lx = width - right - 260
        ly = top + 10 + 24 * k
        cv2.circle(img, (lx, ly - 5), 5, color, -1, aa)
        cv2.putText(img, f"{label} (n={len(points)})", (lx + 14, ly), font, 0.5, INK, 1, aa)
    return img


def _wrap(text: str, max_chars: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > max_chars:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


# A tennis ball is 6.7 cm wide and a torso (hip to shoulder midpoint) roughly 50 cm, so the ball
# radius is about 0.07 torso lengths; the ring is a little larger so the ball stays visible.
BALL_RING_TORSO = 0.09


def draw_ball_ring(image: np.ndarray, ball: np.ndarray, torso: float) -> np.ndarray:
    """The user's ball circled in orange, sized from the torso length in pixels."""
    out = image.copy()
    t = max(int(round(2 * image.shape[1] / 960)), 1)
    b = tuple(ball.astype(int))
    ring = max(int(round(BALL_RING_TORSO * torso)), t * 2)
    cv2.circle(out, b, ring + t, (255, 255, 255), t, cv2.LINE_AA)
    cv2.circle(out, b, ring, SCATTER_COLORS[1], t, cv2.LINE_AA)
    return out


def draw_pro_zones(
    image: np.ndarray,
    zones: list[tuple[int, int, int, int]],
    hip: np.ndarray,
    ball: np.ndarray,
    torso: float,
) -> np.ndarray:
    """Pro contact zones on the user's own body (outer box first, inner box last, pro blue),
    the hip midpoint (white) and the user's ball (orange)."""
    out = image.copy()
    t = max(int(round(2 * image.shape[1] / 960)), 1)
    pro = SCATTER_COLORS[0]
    for k, (x0, y0, x1, y1) in enumerate(zones):
        overlay = out.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), pro, -1)
        out = cv2.addWeighted(overlay, 0.12 + 0.13 * k, out, 0.88 - 0.13 * k, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), pro, t, cv2.LINE_AA)
    h = tuple(hip.astype(int))
    cv2.circle(out, h, t * 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, h, t * 5, INK, t, cv2.LINE_AA)
    return draw_ball_ring(out, ball, torso)


def draw_feedback(
    image: np.ndarray,
    zones: list[tuple[int, int, int, int]],
    hip: np.ndarray,
    ball: np.ndarray,
    torso: float,
    sentence: str,
) -> np.ndarray:
    """``draw_pro_zones`` with the feedback sentence and a legend in a banner below."""
    out = draw_pro_zones(image, zones, hip, ball, torso)
    t = max(int(round(2 * image.shape[1] / 960)), 1)
    scale = 0.75 * image.shape[1] / 1280
    lines = _wrap(sentence, int(image.shape[1] / (19 * scale)))
    line_h = int(34 * scale) + 4
    banner = 2 * line_h + line_h * len(lines)
    framed = np.full((out.shape[0] + banner, out.shape[1], 3), 255, np.uint8)
    framed[: out.shape[0]] = out
    legend = "blue: where pros meet the ball (inner box: middle 50%, outer: middle 80%), "
    legend += "scaled to your body.  white dot: your hip.  orange: your ball."
    texts = [(line, INK) for line in lines] + [(legend, INK_SECONDARY)]
    for i, (text, color) in enumerate(texts):
        y = out.shape[0] + line_h * (i + 1)
        s = scale if color == INK else scale * 0.75
        cv2.putText(framed, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, t, cv2.LINE_AA)
    return framed


def blur_face(image: np.ndarray, keypoints: np.ndarray, torso: float) -> np.ndarray:
    """Copy of ``image`` with the head of one person blurred, with a soft edge.

    ``keypoints`` (17, 2) and ``torso`` are in pixels of ``image``. The result cannot be sharpened
    again as long as the original is not published.
    """
    center = keypoints[:5].mean(axis=0)  # nose, eyes, ears
    radius = FACE_RADIUS * torso
    blurred = cv2.GaussianBlur(image, (0, 0), FACE_BLUR * torso)
    y, x = np.ogrid[: image.shape[0], : image.shape[1]]
    distance = np.hypot(x - center[0], y - center[1])
    weight = np.clip((1.25 * radius - distance) / (0.25 * radius), 0, 1)[:, :, None]
    return (weight * blurred + (1 - weight) * image).round().astype(np.uint8)
