"""Verify SHA-256 of the release files. No extra packages required."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(root=ROOT):
    # Windows can supply the short alias of the temporary directory.
    # Resolve both sides before checking containment.
    root = Path(root).resolve(strict=True)
    inventory = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not inventory:
        raise ValueError("Empty inventory")
    for rel, expected in inventory.items():
        f = root / rel
        if (
            f.is_symlink()
            or not f.resolve().is_relative_to(root)
            or not f.is_file()
            or hashlib.sha256(f.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("File missing or changed: " + rel)
    for folder in ("data", "examples", "rankdrift", "tests", ".github"):
        for f in (root / folder).rglob("*"):
            if (
                f.is_file()
                and "__pycache__" not in f.parts
                and f.relative_to(root).as_posix() not in inventory
            ):
                raise ValueError("Unexpected file: " + str(f.name))
    print("Verified", len(inventory), "release files.")


if __name__ == "__main__":
    verify()
