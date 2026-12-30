"""Prepare the example of the web page: a few forehands, analyzed in advance.

Usage:
    python scripts/build_example.py data/raw/self_feed5.mov --shots 8

Analyzes one of our own videos like the page does and blurs the face. Only our own footage may be
the example (D20).

Writes output/example/example.pkl (pictures around each contact and keypoints, no video) and
output/example/check.jpg. Every forehand counts as confirmed, so look at check.jpg before
uploading: the ring must be on the ball and the ball on the strings, and the face must not be
recognizable.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from tennis_contact.session import analyze, example_from
from tennis_contact.webapp import models, shot_image

OUT = Path("output/example")
TILE = (480, 320)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--shots", type=int, default=8, help="the first so many forehands")
    args = parser.parse_args()

    example = example_from(analyze(args.video, *models()), args.shots)
    OUT.mkdir(parents=True, exist_ok=True)
    example.save(OUT / "example.pkl")

    tiles = [cv2.resize(shot_image(example, shot)[:, :, ::-1], TILE) for shot in example.shots]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(OUT / "check.jpg"), np.vstack(rows))
    for shot, point in example.points():
        print(f"frame {shot.frame}: lateral {point.lateral:.2f}, height {point.height:.2f}")
    print(f"{len(example.shots)} forehands, {(OUT / 'example.pkl').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
