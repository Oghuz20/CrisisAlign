"""Compare the package against one ID-bound clean development prediction."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from crisisalign.config import MANIFEST, verify_file
from crisisalign.inference import CrisisAlign


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--analysis-zip", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--index", type=int, default=0, help="Ordered development CSV index")
    args = parser.parse_args()
    if not 0 <= args.index < 2237:
        parser.error("--index must be between 0 and 2236")
    run = "./routing/runs/control_seed43"
    with ZipFile(args.analysis_zip) as archive:
        preflight_bytes = archive.read("./routing/data/preflight.json")
        preflight = json.loads(preflight_bytes)
        history = json.loads(archive.read(run + "/training.json"))
        validation = json.loads(archive.read(run + "/validation/manifest.json"))
        dev = archive.read("./routing/data/val.csv")
        predictions = archive.read(run + "/validation/pred_val_clean.npz")
    if (preflight["data_sha256"] != MANIFEST["data_sha256"] or
            history["preflight_sha256"] != sha(preflight_bytes) or
            validation["checkpoint_sha256"] != MANIFEST["checkpoint_sha256"] or
            validation["split"] != "val" or
            preflight["data"]["prepared_sha256"]["val"] != sha(dev) or
            validation["predictions"]["clean"] != sha(predictions)):
        raise ValueError("Development inputs do not match the release receipts")
    row = list(csv.DictReader(io.StringIO(dev.decode("utf-8"))))[args.index]
    path = (args.dataset / row["image_path"]).resolve()
    if not path.is_relative_to(args.dataset.resolve()):
        raise ValueError("Validation image falls outside dataset directory")
    verify_file(path, preflight["data"]["image_sha256"][row["image_path"]])
    predictor = CrisisAlign(args.bundle)
    # Prepared captions have already passed the raw cleaner. Apply the original
    # placeholder step exactly once to that prepared string.
    batch = predictor.preprocess(row["text"], path, prepared=True)
    import torch
    with torch.inference_mode():
        output = predictor.model(batch)
    tolerance = {"logit": .15, "probability": .04}
    errors = {}
    with np.load(io.BytesIO(predictions), allow_pickle=False) as expected:
        if (expected["tweet_id"][args.index] != row["tweet_id"] or
                expected["image_id"][args.index] != row["image_id"] or
                expected["checkpoint_sha256"].item() != MANIFEST["checkpoint_sha256"]):
            raise ValueError("Row or checkpoint identity mismatch")
        for key in ("text", "image", "agree"):
            actual = output[key][0]
            reference = torch.from_numpy(np.asarray(expected[key][args.index])).float()
            a = actual.sigmoid() if key == "agree" else actual.softmax(0)
            b = reference.sigmoid() if key == "agree" else reference.softmax(0)
            errors[key] = {"logit": (actual-reference).abs().max().item(),
                           "probability": (a-b).abs().max().item()}
    print(json.dumps({"row": [row["tweet_id"], row["image_id"]], "tolerance": tolerance,
                      "max_absolute_error": errors}, indent=2))
    if any(v[k] > tolerance[k] for v in errors.values() for k in tolerance):
        raise SystemExit("Saved validation output exceeds provisional CPU/producer BF16 tolerance")


if __name__ == "__main__":
    main()
