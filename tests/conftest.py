import subprocess
from pathlib import Path

import pytest


def _make_video(out: Path, extra_args: list[str] | None = None) -> Path:
    """30 frames of a 320x240 test pattern at 30 fps, with a 1 s sine tone."""
    # fmt: off
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(out),
    ]
    # fmt: on
    subprocess.run(cmd, check=True)
    if extra_args:
        rotated = out.with_name(out.stem + "_rot.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                *extra_args,
                "-i",
                str(out),
                "-c",
                "copy",
                str(rotated),
            ],
            check=True,
        )
        return rotated
    return out


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video(tmp_path_factory.mktemp("video") / "tiny.mp4")


@pytest.fixture(scope="session")
def rotated_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Same clip with a 90-degree display rotation flag, like a portrait phone video."""
    return _make_video(tmp_path_factory.mktemp("video") / "tiny.mp4", ["-display_rotation", "90"])
