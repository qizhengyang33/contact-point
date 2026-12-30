"""Evaluate automatic contact-frame detection against the manual labels.

Usage:
    python scripts/eval_contact.py                 # every video with labels and pose.npz
    python scripts/eval_contact.py self_feed5 self_feed6

Needs output/<video>/pose.npz from scripts/run_pose.py. Prints, per video and per frame
rate, how many labeled forehands were found, missed or detected without a label, and the
timing error in ms and frames. Also the error of the wrist-speed peak alone, as a baseline.

Outputs:
    output/contact_eval.csv              one row per labeled contact and per extra detection
    output/<video>/contact_eval.jpg      worst cases: labeled frame | detected frame
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.annotations import load_labels, merge_adjacent
from tennis_contact.audio import load_audio
from tennis_contact.contact import ContactEstimate, Match, detect_contacts, match_to_labels
from tennis_contact.pose import PoseTrack
from tennis_contact.video import frame_times, read_frames

SAMPLE_RATE = 48000
WORST_SHOWN = 8


def transient(path: Path) -> np.ndarray:
    samples = load_audio(path, SAMPLE_RATE)
    return np.abs(np.diff(samples, prepend=samples[:1]))


def find_video(raw_dir: Path, name: str) -> Path:
    return next(p for p in raw_dir.iterdir() if p.name == name or p.stem == name)


def summarize(name: str, rows: list[dict]) -> str:
    matched = [r for r in rows if r["kind"] == "matched"]
    err_ms = np.abs([r["error_ms"] for r in matched])
    err_frames = np.abs([r["error_frames"] for r in matched])
    swing_ms = np.abs([r["swing_error_ms"] for r in matched])
    n_labels = sum(r["kind"] in ("matched", "missed") for r in rows)
    n_missed = sum(r["kind"] == "missed" for r in rows)
    n_extra = sum(r["kind"] == "extra" for r in rows)
    n_audio = sum(r["source"] == "audio" for r in matched)
    if not matched:
        return f"{name:<14} labels {n_labels:3d}  nothing matched"
    return (
        f"{name:<14} labels {n_labels:3d}  missed {n_missed:2d}  extra {n_extra:2d}  "
        f"audio {n_audio:3d}/{len(matched):<3d} |  error ms: median {np.median(err_ms):5.1f}  "
        f"mean {err_ms.mean():5.1f}  max {err_ms.max():6.1f}  | <=1 frame "
        f"{100 * np.mean(err_frames <= 1):3.0f}%  | wrist peak alone: median "
        f"{np.median(swing_ms):5.1f} ms"
    )


def evaluate_video(video: Path, label_frames: list[int], out_dir: Path) -> list[dict]:
    track = PoseTrack.load(out_dir / video.stem / "pose.npz")
    times = frame_times(video)
    times -= times[0]
    fps = 1 / float(np.median(np.diff(times)))
    estimates = detect_contacts(track, times, transient(video), SAMPLE_RATE)
    matches, extra = match_to_labels(estimates, label_frames, times)
    rows = [match_row(video.name, fps, m, times) for m in matches]
    rows += [extra_row(video.name, fps, e) for e in extra]
    return rows


def match_row(video: str, fps: float, m: Match, times: np.ndarray) -> dict:
    e = m.estimate
    return {
        "video": video,
        "fps": round(fps),
        "kind": "matched" if e else "missed",
        "label_frame": m.label_frame,
        "detected_frame": e.frame if e else "",
        "source": e.source if e else "",
        "audio_ratio": round(e.audio_ratio, 1) if e else "",
        "error_ms": round(1000 * m.error_s, 1) if e else "",
        "error_frames": e.frame - m.label_frame if e else "",
        "swing_error_ms": round(1000 * (times[e.swing_frame] - m.label_time_s), 1) if e else "",
    }


def extra_row(video: str, fps: float, e: ContactEstimate) -> dict:
    return {
        "video": video,
        "fps": round(fps),
        "kind": "extra",
        "label_frame": "",
        "detected_frame": e.frame,
        "source": e.source,
        "audio_ratio": round(e.audio_ratio, 1),
        "error_ms": "",
        "error_frames": "",
        "swing_error_ms": "",
    }


def worst_cases(rows: list[dict]) -> list[dict]:
    """Missed and extra first, then the largest timing errors."""
    bad = [r for r in rows if r["kind"] != "matched"]
    matched = sorted((r for r in rows if r["kind"] == "matched"), key=lambda r: -abs(r["error_ms"]))
    return (bad + matched)[:WORST_SHOWN]


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    tile = tile.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(tile, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)  # fmt: skip
    return tile


def worst_case_sheet(video: Path, cases: list[dict], width: int = 480) -> np.ndarray | None:
    """One row per case: labeled frame | detected frame (black if absent)."""
    wanted = {r[k] for r in cases for k in ("label_frame", "detected_frame") if r[k] != ""}
    if not wanted:
        return None
    times = frame_times(video)
    frames = {}
    for i in wanted:  # seeking to each frame is much faster than decoding the whole video
        frame = read_frames(video, times, i, 1)[0]
        frames[i] = cv2.resize(frame, (width, round(width * frame.shape[0] / frame.shape[1])))
    blank = np.zeros_like(next(iter(frames.values())))
    rows = []
    for r in cases:
        lf, df = r["label_frame"], r["detected_frame"]
        left = caption(frames[lf], f"label {lf}") if lf != "" else caption(blank, "no label")
        info = f"detected {df} ({r['source']}"
        info += f", {r['error_ms']:+.0f} ms)" if r["error_ms"] != "" else ")"
        right = caption(frames[df], info) if df != "" else caption(blank, "missed")
        rows.append(np.hstack([left, right]))
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="*", help="video names or stems (default: all)")
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/contacts.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--no-images", action="store_true", help="skip contact_eval.jpg")
    args = parser.parse_args()

    labels = merge_adjacent(load_labels(args.labels))
    names = args.videos or sorted({lb.video for lb in labels})
    all_rows = []
    for name in names:
        video = find_video(args.raw_dir, name)
        if not (args.out_dir / video.stem / "pose.npz").exists():
            print(f"{video.name:<14} skipped: no pose.npz (run scripts/run_pose.py first)")
            continue
        frames = [lb.frame for lb in labels if lb.video == video.name]
        rows = evaluate_video(video, frames, args.out_dir)
        all_rows += rows
        print(summarize(video.name, rows))
        if not args.no_images:
            sheet = worst_case_sheet(video, worst_cases(rows))
            if sheet is not None:
                cv2.imwrite(str(args.out_dir / video.stem / "contact_eval.jpg"), sheet)

    print()
    for fps in sorted({r["fps"] for r in all_rows}):
        print(summarize(f"all {fps} fps", [r for r in all_rows if r["fps"] == fps]))

    csv_path = args.out_dir / "contact_eval.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nPer-contact results: {csv_path}")


if __name__ == "__main__":
    main()
