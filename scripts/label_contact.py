"""Label forehand contact frames in a video, frame by frame.

Usage:
    python scripts/label_contact.py data/raw/self_feed5.mov
    python scripts/label_contact.py data/raw/self_feed5.mov --ball-mode   # click the balls

The first run decodes every frame into a JPEG cache under output/cache/ (takes a while for
long videos). Labels are written to data/annotations/contacts.csv after every change.
"""

import argparse
from pathlib import Path

from tennis_contact.annotations import load_ball_points, load_labels
from tennis_contact.audio import DEFAULT_SAMPLE_RATE, find_peaks, load_audio, transient_envelope
from tennis_contact.labeling import LabelingSession, run
from tennis_contact.video import extract_frames_to_jpeg, frame_times, probe_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/contacts.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("output/cache"))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--balls", type=Path, default=Path("data/annotations/ball_points.csv"))
    parser.add_argument(
        "--ball-mode", action="store_true", help="start at the first contact without a ball point"
    )
    args = parser.parse_args()

    info = probe_video(args.video)
    frames_dir = args.cache_dir / args.video.stem / "frames"
    print(f"Decoding {info.num_frames} frames to {frames_dir} (cached after the first run)...")
    extract_frames_to_jpeg(args.video, frames_dir)

    times = frame_times(args.video)
    times -= times[0]
    envelope = transient_envelope(
        load_audio(args.video), DEFAULT_SAMPLE_RATE, times, window_s=1 / info.measured_fps
    )
    peaks = find_peaks(envelope, min_gap=int(0.3 * info.measured_fps))
    print(f"{len(peaks)} audio peaks found (candidate hits, bounces and other sounds)")

    session = LabelingSession(
        video_name=args.video.name,
        frames_dir=frames_dir,
        times_s=times,
        envelope=envelope,
        peaks=peaks,
        csv_path=args.labels,
        ball_csv_path=args.balls,
        full_width=info.width,
    )
    session.seek(args.start_frame)
    if args.ball_mode:
        session.labels = load_labels(args.labels)
        session.balls = load_ball_points(args.balls)
        todo = [f for f in session.contact_frames() if session.ball_at(f) is None]
        print(f"{len(todo)} contacts without a ball point")
        session.seek(todo[0] if todo else args.start_frame)
    run(session, fps=info.measured_fps)


if __name__ == "__main__":
    main()
