"""Collect everything the public web page needs in output/space/ (nothing is uploaded).

Usage:
    python scripts/prepare_space.py

Needs output/reference/ (build_reference.py) and output/example/ (build_example.py). It holds
no video and no key; the DeepSeek key is set as a secret in the settings of the Space.
"""

import shutil
from pathlib import Path

from tennis_contact.session import Session

SPACE = Path("output/space")
EXAMPLE = "output/example/example.pkl"
FILES = {  # source -> place in the Space
    "deploy/Dockerfile": "Dockerfile",
    "deploy/README.md": "README.md",
    "deploy/requirements.txt": "requirements.txt",
    "app.py": "app.py",
    "pyproject.toml": "pyproject.toml",
    "LICENSE": "LICENSE",
    "output/reference/reference.csv": "output/reference/reference.csv",
    "output/reference/reference_summary.json": "output/reference/reference_summary.json",
    EXAMPLE: EXAMPLE,
}


def main() -> None:
    player = Session.load(Path(EXAMPLE)).player
    if player:
        raise SystemExit(
            f"The example is footage of {player}. Only our own footage may be uploaded."
        )
    shutil.rmtree(SPACE, ignore_errors=True)
    for source, target in FILES.items():
        (SPACE / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, SPACE / target)
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree("src/tennis_contact", SPACE / "src/tennis_contact", ignore=skip)
    for path in sorted(p for p in SPACE.rglob("*") if p.is_file()):
        print(f"{path.stat().st_size / 1e6:7.2f} MB  {path.relative_to(SPACE)}")


if __name__ == "__main__":
    main()
