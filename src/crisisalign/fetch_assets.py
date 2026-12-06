"""Explicit, online acquisition of pinned metadata only. Inference stays offline."""

import argparse
import shutil
import tempfile
from pathlib import Path

from .config import MANIFEST, verify_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    from huggingface_hub import hf_hub_download

    for kind, asset in MANIFEST["assets"].items():
        target = directory / kind
        target.mkdir(parents=True, exist_ok=True)
        for filename, digest in asset["sha256"].items():
            path = target / filename
            if path.exists():
                verify_file(path, digest)
                continue
            with tempfile.TemporaryDirectory(dir=target) as temporary:
                fetched = Path(hf_hub_download(asset["repo"], filename, revision=asset["revision"],
                                               local_dir=temporary))
                verify_file(fetched, digest)
                shutil.copyfile(fetched, path)


if __name__ == "__main__":
    main()
