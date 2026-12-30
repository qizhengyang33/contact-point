"""Print basic properties of a video and save a contact sheet of thumbnails.

Usage:
    python scripts/inspect_video.py data/raw/self_feed1.mov [more videos ...]
"""

import argparse
from pathlib import Path

from tennis_contact.video import VideoInfo, make_contact_sheet, probe_video


def format_info(info: VideoInfo) -> str:
    vfr = "  (variable frame rate)" if info.is_variable_frame_rate else ""
    return "\n".join(
        [
            f"file          {info.path.name}",
            f"resolution    {info.width} x {info.height}  (rotation flag {info.rotation} deg)",
            f"frames        {info.num_frames}",
            f"duration      {info.duration_s:.2f} s",
            f"fps nominal   {info.nominal_fps:.3f}",
            f"fps measured  {info.measured_fps:.3f}{vfr}",
            f"frame step    {1000 / info.measured_fps:.1f} ms",
            f"audio         {'yes' if info.has_audio else 'no'}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    for video in args.videos:
        info = probe_video(video)
        print(format_info(info))
        sheet = args.out_dir / video.stem / "contact_sheet.jpg"
        make_contact_sheet(video, sheet)
        print(f"sheet         {sheet}\n")


if __name__ == "__main__":
    main()
