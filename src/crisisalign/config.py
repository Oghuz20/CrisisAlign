import hashlib
import json
from importlib.resources import files
from pathlib import Path

MANIFEST = json.loads(files("crisisalign").joinpath("manifest.json").read_text(encoding="utf-8"))
CLASSES = tuple(MANIFEST["classes"])


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Expected {expected}, got {actual}")


def verify_bundle(directory: Path) -> None:
    verify_file(directory / "crisisalign-v5-seed43.pt", MANIFEST["checkpoint_sha256"])
    for kind, asset in MANIFEST["assets"].items():
        for name, digest in asset["sha256"].items():
            verify_file(directory / kind / name, digest)
