"""Rescore explicit validation prediction archives without a model or dataset."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.artifacts import (CONDITIONS, evaluation_directory, identity, objectives, read_json,
                           report_model_name, sha256, validate_training)
from src.config import CLASSES, CRITICAL_CLASS, ROOT
from src.metrics import agreement_metrics, class_metrics, disagreement_scores, softmax
from src.rescore_report import BUDGETS, write_report

TARGETS = ("y_text_label", "y_image_label", "y_agree")
CRITICAL = CLASSES.index(CRITICAL_CLASS)


def relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def targets_by_id(arrays):
    ids = []
    for key in ("tweet_id", "image_id"):
        values = arrays[key]
        if values.ndim != 1 or values.dtype.kind != "U" or not all(v.strip() for v in values):
            raise ValueError(f"Invalid {key}")
        ids.append(values.tolist())
    ids = list(zip(*ids, strict=True))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate row IDs")
    for key in TARGETS:
        values = arrays[key]
        limit = 2 if key == "y_agree" else len(CLASSES)
        if (values.shape != (len(ids),) or values.dtype.kind not in "biuf" or
                not np.isin(values, np.arange(limit)).all()):
            raise ValueError(f"Invalid target array {key}")
    if not np.array_equal(arrays["y_agree"], arrays["y_text_label"] == arrays["y_image_label"]):
        raise ValueError("Agreement target differs from category equality")
    return dict(zip(ids, zip(*(arrays[key].tolist() for key in TARGETS)), strict=True))


def validate_predictions(arrays, condition, source_config_hash):
    targets = targets_by_id(arrays)
    n = len(targets)
    for head in ("text", "image", "agree"):
        shape = (n,) if head == "agree" else (n, len(CLASSES))
        logits = arrays.get(head)
        if logits is None or logits.shape != shape or logits.dtype.kind != "f" or not np.isfinite(logits).all():
            raise ValueError(f"Missing or invalid {head} logits")
    if "class_order" in arrays:
        if not np.array_equal(arrays["class_order"], CLASSES):
            raise ValueError("Unexpected class order")
    else:
        canonical = (ROOT / "src/config.py").read_bytes().replace(b"\r\n", b"\n")
        known = {hashlib.sha256(content).hexdigest() for content in
                 (canonical, canonical.replace(b"\n", b"\r\n"))}
        if source_config_hash not in known:
            raise ValueError("Cannot establish the class order of this legacy archive")
    flags = []
    for head in ("text", "image"):
        key = f"has_{head}"
        if key not in arrays:
            if "class_order" in arrays or any(f"has_{h}" in arrays for h in ("text", "image")):
                raise ValueError(f"Missing availability array {key}")
            flags.append(np.full(n, condition != f"{head}_missing"))
        else:
            flag = arrays[key]
            if flag.shape != (n,) or flag.dtype.kind not in "biuf" or not np.isin(flag, [0, 1]).all():
                raise ValueError(f"Invalid availability array {key}")
            flags.append(flag.astype(bool))
    return targets, flags


def rank_metrics(scores, positive, ids):
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    n, positives = len(order), int(positive.sum())
    tp = np.cumsum(positive[order])
    measured = agreement_metrics(scores, ~positive)
    count = int((scores > .5).sum())
    metrics = {
        **{key: measured.get(f"conflict_{key}") for key in ("ap", "auroc", "precision", "recall", "f1")},
        "alert_count": count,
        "alert_rate": count / n,
        "positives": positives,
        "prevalence": positives / n,
    }
    for budget in BUDGETS:
        count = n * budget // 100
        hits = int(tp[count - 1]) if count else 0
        metrics.update({f"budget_{budget}_alerts": count, f"budget_{budget}_tp": hits,
                        f"budget_{budget}_precision": hits / max(count, 1),
                        f"budget_{budget}_recall": hits / max(positives, 1)})
    if not positives:
        return metrics, (np.array([0, 1]), np.array([0, 0]))
    precision, recall, _ = precision_recall_curve(positive, scores)
    return metrics, (recall[::-1], precision[::-1])


def classification(logits, truth):
    base = class_metrics(logits, truth)
    critical = truth == CRITICAL
    called = logits.argmax(axis=1) == CRITICAL
    support, predicted = int(critical.sum()), int(called.sum())
    hits = int((critical & called).sum())
    return {**{key: base[key] for key in ("macro_f1", "ece", "critical_recall")},
            "critical_precision": hits / max(predicted, 1),
            "critical_f1": 2 * hits / max(support + predicted, 1),
            "critical_tp": hits, "critical_support": support}


def score_arrays(arrays, flags, mask):
    """Score a fixed set of rows with all warning methods and classifier metrics."""
    positive = arrays["y_agree"][mask] == 0
    row_ids = [(t, i) for t, i in zip(arrays["tweet_id"][mask], arrays["image_id"][mask])]
    heads = {f"{head}_{key}": value for head in ("text", "image")
             for key, value in classification(arrays[head][mask], arrays[f"y_{head}_label"][mask]).items()}
    for method, score in disagreement_scores(arrays, *flags).items():
        metrics, curve = rank_metrics(score[mask], positive, row_ids)
        yield {"method": method, "rows": len(row_ids), **heads, **metrics}, curve


def evaluation_metadata(run, manifest, objective):
    directory = evaluation_directory(run, objective)
    record = manifest["checkpoints"][objective]
    if record is None:
        raise ValueError(f"No {objective} checkpoint in {run}")
    path = directory / "evaluation_val.json"
    meta = read_json(path)
    metrics_path = directory / "eval_val.json"
    if (meta["dataset"] != manifest["dataset"]["val"] or meta["dataset"]["file"] != "val.csv" or
            meta["checkpoint"] != record or meta["config_sha256"] != manifest["config_sha256"] or
            set(meta["predictions"]) != set(CONDITIONS) or
            sha256(metrics_path) != meta["metrics_sha256"]):
        raise ValueError(f"Evaluation provenance mismatch in {path}")
    return directory, meta


def run_provenance(run, manifest, objective, meta):
    config = manifest["training_config"]
    source = manifest["provenance"]
    return {
        "run_id": run.name, "run_dir": relative(run), "recipe": config["recipe"],
        "model": report_model_name(config), "arm": config.get("image_class_weighting", "unweighted"),
        "seed": config["seed"], "n_seeds": 1, "objective": objective,
        "epoch": meta["checkpoint"]["epoch"], "split": "val",
        "source_commit": source["git_commit"], "source_dirty": source["source_dirty"],
        "training_device": source["device"], "training_precision": source["autocast_dtype"] or "FP32",
        "training_gpu": source.get("gpu"), "training_torch": source["packages"]["torch"],
        "evaluation_device": meta["device"], "evaluation_precision": meta["autocast_dtype"] or "FP32",
        "evaluation_torch": meta["torch"],
        "data_protocol": "official train/dev membership with annotation and readability filters",
        "train_sha256": manifest["dataset"]["train"]["sha256"], "val_sha256": meta["dataset"]["sha256"],
        "config_sha256": manifest["config_sha256"], "checkpoint_sha256": meta["checkpoint"]["sha256"],
        "metrics_sha256": meta["metrics_sha256"],
        "evaluation_manifest": relative(evaluation_directory(run, objective) / "evaluation_val.json"),
        "evaluation_manifest_sha256": sha256(evaluation_directory(run, objective) / "evaluation_val.json"),
    }


def rescore_runs(runs, checkpoint, diagnostic_path):
    diagnostic = read_json(diagnostic_path) if diagnostic_path else None
    overlap = set()
    if diagnostic:
        if diagnostic["class_order"] != CLASSES:
            raise ValueError("Duplicate diagnostic has a different class order")
        overlap = {(row["tweet_id"], row["image_id"]) for row in diagnostic["exact_image_overlap"]}
        if len(overlap) != len(diagnostic["exact_image_overlap"]):
            raise ValueError("Duplicate row IDs in overlap diagnostic")
    references = {}
    validation = None
    rows, curves = [], []
    for run in runs:
        manifest = validate_training(run, check_last=False, check_weights=False)
        config = manifest["training_config"]
        if config["model"] != "multimodal" or config["quick"]:
            raise ValueError(f"Expected a full fusion run: {run}")
        if validation is None:
            validation = manifest["dataset"]["val"]
        elif validation != manifest["dataset"]["val"]:
            raise ValueError(f"Validation fingerprints differ across runs: {run}")
        if diagnostic and manifest["dataset"] != diagnostic["dataset"]:
            raise ValueError("Duplicate diagnostic has different train/dev fingerprints")
        for objective in objectives(config) if checkpoint == "all" else (checkpoint,):
            directory, meta = evaluation_metadata(run, manifest, objective)
            provenance = run_provenance(run, manifest, objective, meta)
            clean = None
            for condition in CONDITIONS:
                path = directory / f"pred_val_{condition}.npz"
                if not path.is_file():
                    raise ValueError(f"Missing validation predictions: {path}. Summary metrics cannot be rescored.")
                if sha256(path) != meta["predictions"][condition]:
                    raise ValueError(f"Prediction hash mismatch: {path}")
                arrays = load_arrays(path)
                targets, flags = validate_predictions(
                    arrays, condition, manifest["provenance"]["source_sha256"]["config.py"])
                availability = dict(zip(targets, zip(*flags), strict=True))
                paired = (targets, availability)
                if condition == "clean":
                    clean = targets
                if targets.keys() != clean.keys():
                    raise ValueError(f"Recipient row identities differ from clean: {path}")
                if condition.endswith("_missing") and targets != clean:
                    raise ValueError(f"Missing-input targets differ from clean: {path}")
                # Swap targets depend on seed. Clean and missing targets do not.
                key = (condition, config["seed"] if condition.endswith("_swapped") else None)
                if references.setdefault(key, paired) != paired:
                    raise ValueError(f"Validation row IDs, targets or availability do not align: {path}")
                ids = list(targets)
                subsets = {"full": np.ones(len(ids), bool)}
                if condition == "clean" and diagnostic:
                    if not overlap or not overlap <= targets.keys():
                        raise ValueError("Duplicate diagnostic does not align with validation IDs")
                    subsets["without_exact_train_images"] = np.array([key not in overlap for key in ids])
                for subset, mask in subsets.items():
                    if not mask.any():
                        raise ValueError(f"No rows in {subset}")
                    for scores, curve in score_arrays(arrays, flags, mask):
                        rows.append({**provenance, "condition": condition, "subset": subset,
                                     **scores,
                                     "prediction_path": relative(path),
                                     "prediction_sha256": meta["predictions"][condition],
                                     "availability": "archive flags" if "has_text" in arrays else "legacy condition"})
                        if (condition == "clean" and subset == "full" and
                                scores["method"] in ("learned", "label_derived")):
                            curves.append((rows[-1], curve))
    return rows, curves


def historical_reference():
    paths = [ROOT / f"runs/v2/{head}_seed42/pred_val_clean.npz" for head in ("text", "image")]
    text, image = map(load_arrays, paths)
    if any(not np.array_equal(text[key], image[key]) for key in TARGETS):
        raise ValueError("Historical independent archives have different target sequences")
    t, i = softmax(text["text"]), softmax(image["image"])
    positive = text["y_agree"] == 0
    ids = [(n, n) for n in range(len(positive))]
    soft, _ = rank_metrics(1 - (t * i).sum(1), positive, ids)
    hard, _ = rank_metrics((t.argmax(1) != i.argmax(1)).astype(float), positive, ids)
    return {"alignment": "positional only; archives do not contain stable row IDs",
            "artifacts": {relative(path): sha256(path) for path in paths}, "soft": soft, "hard": hard}


def gpu_summary(runs, diagnostic_path):
    diagnostic = read_json(diagnostic_path)
    rows = []
    for run in runs:
        manifest = validate_training(run, check_last=False, check_weights=False)
        if (manifest["dataset"] != diagnostic["dataset"] or manifest["provenance"]["device"] != "cuda" or
                manifest != diagnostic["runs"][run.name]["manifest"]):
            raise ValueError(f"Not a CUDA run matching this diagnostic: {run}")
        for objective in objectives(manifest["training_config"]):
            directory, meta = evaluation_metadata(run, manifest, objective)
            missing = [f"pred_val_{c}.npz" for c in CONDITIONS
                       if not (directory / f"pred_val_{c}.npz").is_file()]
            for condition, summary in diagnostic["metrics"][f"{run.name}:{objective}"].items():
                if condition not in ("clean", "clean_without_exact_images"):
                    continue
                image = summary["classification"]["all"]["image"]
                saved = read_json(directory / "eval_val.json")["clean"]["all"]
                rows.append({**run_provenance(run, manifest, objective, meta), "condition": condition,
                             "archive_status": "summary evidence only", "method": "learned",
                             "missing_prediction_files": " ".join(missing),
                             "rows": summary["rows"], "prevalence": summary["prevalence"],
                             "alert_rate": summary["alert_rate"], **summary["warning"],
                             "image_macro_f1": image["macro_f1"],
                             **{f"critical_{k}": v for k, v in image["classes"][CRITICAL_CLASS].items()},
                             **({"image_ece": saved["image"]["ece"], "text_macro_f1": saved["text"]["macro_f1"]}
                                if condition == "clean" else {})})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=("all", "classification", "warning"), default="all")
    parser.add_argument("--tag", required=True, help="New name under report/validation_rescore/")
    parser.add_argument("--overlap-report", type=Path)
    parser.add_argument("--historical-pair", action="store_true")
    parser.add_argument("--gpu-summary-run", action="append", type=Path, default=[])
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag accepts letters, digits, underscores and hyphens")
    if args.gpu_summary_run and not args.overlap_report:
        parser.error("--gpu-summary-run requires --overlap-report")
    try:
        runs = [path.resolve() for path in args.run_dir]
        if len(set(runs)) != len(runs):
            raise ValueError("Duplicate run directories")
        output = ROOT / "report" / "validation_rescore" / args.tag
        if output.exists():
            raise ValueError(f"Output already exists: {output}. Use a new tag.")
        rows, curves = rescore_runs(runs, args.checkpoint, args.overlap_report)
        historical = historical_reference() if args.historical_pair else None
        gpu = gpu_summary([path.resolve() for path in args.gpu_summary_run],
                          args.overlap_report) if args.gpu_summary_run else []
        overlap_record = ({"path": relative(args.overlap_report.resolve()),
                           "sha256": sha256(args.overlap_report)} if args.overlap_report else None)
        write_report(output, rows, curves, historical, gpu, overlap_record)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as error:
        parser.exit(1, f"Rescoring blocked: {error}\n")
    print(output)


if __name__ == "__main__":
    main()

