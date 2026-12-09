"""Reproduce clean development metrics from verified saved logits or local CPU inference."""
import argparse
import io
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/official_test"))
from dev_audit import CHECKPOINT, CLASSES, cls, ranking, read_rows, sha, softmax

PREFIX = "./routing/runs/control_seed43"


def verified_inputs(archive, manifest):
    with ZipFile(archive) as z:
        preflight_raw = z.read("./routing/data/preflight.json")
        dev_raw = z.read("./routing/data/val.csv")
    if sha(preflight_raw) != manifest["receipts_sha256"]["preflight"]:
        raise ValueError("Unexpected training preflight digest")
    preflight = json.loads(preflight_raw)
    if (sha(dev_raw) != preflight["data"]["prepared_sha256"]["val"] or
            preflight["data"]["classes"] != list(CLASSES) or
            preflight["data_sha256"] != manifest["data_sha256"]):
        raise ValueError("Unexpected prepared development identity")
    rows = read_rows(dev_raw)
    if len(rows) != 2237 or len({(r["tweet_id"], r["image_id"]) for r in rows}) != 2237:
        raise ValueError("Unexpected development support")
    return rows, preflight


def saved_logits(archive, manifest, rows):
    with ZipFile(archive) as z:
        receipt_raw = z.read(PREFIX + "/validation/manifest.json")
        raw = z.read(PREFIX + "/validation/pred_val_clean.npz")
    receipt = json.loads(receipt_raw)
    if (sha(receipt_raw) != manifest["receipts_sha256"]["validation"] or
            receipt["split"] != "val" or receipt["checkpoint_sha256"] != CHECKPOINT or
            receipt["data_sha256"] != manifest["data_sha256"] or
            sha(raw) != receipt["predictions"]["clean"]):
        raise ValueError("Unexpected saved prediction identity")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        if (a["checkpoint_sha256"].item() != CHECKPOINT or tuple(a["class_order"]) != CLASSES or
                list(zip(a["tweet_id"], a["image_id"])) != [(r["tweet_id"], r["image_id"]) for r in rows]):
            raise ValueError("Saved predictions do not align to prepared development rows")
        for head in ("text", "image"):
            if a[f"y_{head}_label"].tolist() != [CLASSES.index(r[head+"_label"]) for r in rows]:
                raise ValueError(f"Saved {head} targets do not align")
        return {h: a[h] for h in ("text", "image")}


def infer_logits(bundle, dataset, rows, preflight):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from crisisalign.config import verify_file
    from crisisalign.inference import CrisisAlign

    torch.set_num_threads(4)
    root = dataset.resolve()
    paths = []
    for row in rows:
        name = row["image_path"]
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path escapes dataset")
        verify_file(path, preflight["data"]["image_sha256"][name])
        paths.append(path)
    model = CrisisAlign(bundle, device="cpu")
    out = {h: [] for h in ("text", "image")}
    with torch.inference_mode():
        for row, path in zip(rows, paths):
            batch = model.preprocess(row["text"], path, prepared=True)
            result = model.model(batch)
            for head in out:
                out[head].append(result[head][0].numpy())
    return {head: np.stack(values) for head, values in out.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    for name in ("saved", "infer"):
        command = commands.add_parser(name)
        command.add_argument("--analysis-zip", type=Path, required=True)
        command.add_argument("--output", type=Path)
        if name == "infer":
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--bundle", type=Path, default=Path("model/local"))
            command.add_argument("--limit", type=int, help="Smoke subset size; not a full result")
    args = cli.parse_args()
    from crisisalign.config import MANIFEST
    if MANIFEST["checkpoint_sha256"] != CHECKPOINT:
        raise ValueError("Unexpected release checkpoint manifest")
    rows, preflight = verified_inputs(args.analysis_zip, MANIFEST)
    if args.mode == "saved":
        logits = saved_logits(args.analysis_zip, MANIFEST, rows)
    else:
        if args.limit is not None:
            if not 1 <= args.limit <= len(rows):
                cli.error("--limit must be between 1 and 2237")
            rows = rows[:args.limit]
        logits = infer_logits(args.bundle, args.dataset, rows, preflight)
    targets = {h: np.array([CLASSES.index(r[h+"_label"]) for r in rows]) for h in logits}
    prob = {h: softmax(v) for h,v in logits.items()}
    truth = targets["text"] != targets["image"]
    score = 1-(prob["text"]*prob["image"]).sum(1)
    warnings, _ = ranking(score,truth,np.array([r["tweet_id"] for r in rows]),np.array([r["image_id"] for r in rows]))
    report = {
        "mode": args.mode, "split": "development", "pairs": len(rows), "complete": len(rows)==2237,
        "checkpoint_sha256": CHECKPOINT, "prepared_val_sha256": preflight["data"]["prepared_sha256"]["val"],
        "disagreements": int(truth.sum()),
        **{h: cls(prob[h],targets[h]) for h in prob}, "label_derived": warnings,
    }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered+"\n")
    print(rendered)


if __name__ == "__main__":
    main()
