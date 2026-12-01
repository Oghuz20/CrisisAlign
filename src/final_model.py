"""Frozen seed-42 final-model workflow. Model selection reads validation only."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.artifacts import (CONDITIONS, FINAL_EXPERIMENT_TAG, dataset_metadata, evaluation_complete,
                           identity, read_json, run_directory, sha256, training_config,
                           validate_checkpoint, validate_training, write_json)
from src.config import CLASSES, IMAGE_SIZE, MAX_TEXT_LEN, MERGE, PROCESSED_DIR, ROOT, SPLIT_DIR, SPLIT_FILES
from src.model_package import load_package, verify_package
from src.rescore import load_arrays, relative, rescore_runs, score_arrays, validate_predictions
from src.rescore_report import BUDGETS, csv_table, render, table, write_report

TAG = FINAL_EXPERIMENT_TAG
SEED = 42
TEXT_MODEL = "distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
ARMS = ("control", "weighted")
RESULTS = ROOT / "report" / "final_model" / TAG
PACKAGE = ROOT / "model_packages" / TAG
TEST_WORK = ROOT / "model_packages" / f"{TAG}-test"
REFERENCE = ROOT / "runs/disagreement/v2/multimodal_seed42-97ef3b3f118e5d40"
POLICY = {
    "version": 1, "seed": SEED, "checkpoint_objective": "classification",
    "selection_split": "val", "selection_condition": "clean", "primary": "label_derived_ap",
    "minimum_ap_gain": .005, "max_macro_f1_drop_each": .01,
    "max_critical_precision_drop": .05, "max_image_ece_increase": .02,
    "require_non_decrease": ["image_critical_tp", "image_critical_f1", "budget_60_tp"],
    "score": "label_derived with both modalities; learned with one modality missing",
    "threshold": .5, "threshold_operator": ">", "budgets_percent": list(BUDGETS),
    "budget_rule": "floor; ties sorted lexically by (tweet_id, image_id)",
    "conditions": list(CONDITIONS),
    "comparisons": "Control challenges a compatible v2 reference. Weighted must clear both control and incumbent.",
}


def arguments(arm):
    common = ["--model", "multimodal", "--recipe", "v3", "--tag", TAG, "--seed", str(SEED),
              "--device", "cuda", "--workers", "6", "--batch-size", "32", "--epochs", "5",
              "--patience", "2", "--label-smoothing", "0.1", "--modality-dropout", "0",
              "--swap-aug", "0", "--lr-text", "2e-5", "--lr-image", "1e-4", "--lr-head", "1e-3",
              "--weight-decay", "0.05", "--text-model", TEXT_MODEL, "--text-revision", REVISION]
    return common + (["--image-class-weighting", "capped-sqrt"] if arm == "weighted" else [])


def specifications():
    configs = {arm: training_config(arguments(arm))[0] for arm in ARMS}
    return {arm: (run_directory(config), config) for arm, config in configs.items()}


def command(module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], cwd=ROOT, check=True)


def split_ids(split, expected_count=None):
    seen, tweets = set(), set()
    with (PROCESSED_DIR / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["tweet_id"], row["image_id"])
            text, image = row["text_label"], row["image_label"]
            if (not all(key) or key in seen or text not in CLASSES or image not in CLASSES or
                    row["agree"] != str(int(text == image))):
                raise ValueError(f"Invalid processed {split} identity or mapped target: {key}")
            seen.add(key)
            tweets.add(key[0])
    if expected_count is not None and len(seen) != expected_count:
        raise ValueError(f"Expected {expected_count} official {split} pairs; found {len(seen)}")
    official = json.loads((SPLIT_DIR / SPLIT_FILES[split]).read_text(encoding="utf-8"))
    official_ids = {(str(row["tweet_id"]), str(row["image_id"])) for row in official}
    if seen != official_ids:
        raise ValueError(f"Processed {split} pair IDs differ from the official split")
    return tweets


def train_dev():
    data = {split: dataset_metadata(split) for split in ("train", "val")}
    if split_ids("train", 13608) & split_ids("val", 2237):
        raise ValueError("Train and validation share tweet IDs")
    return data


def cuda_preflight():
    import torch

    from src.precision import autocast_dtype

    if not torch.cuda.is_available():
        raise ValueError("The frozen training and validation plan requires CUDA")
    dtype = autocast_dtype(torch.device("cuda"))
    print(f"CUDA {torch.version.cuda} | {torch.cuda.get_device_name()} | {dtype}")
    return str(dtype)


def check_committed_sources():
    if subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain", "--", "src"],
                               cwd=ROOT, text=True).strip():
        raise ValueError("Use the reviewed committed release sources on the GPU machine")


def training_record(arm, dataset):
    run, config = specifications()[arm]
    manifest = validate_training(run, config, check_last=False)
    origin = manifest["provenance"]
    if (manifest["dataset"] != dataset or manifest["pretrained"]["text_revision"] != REVISION or
            origin["source_dirty"] is not False or not origin["git_commit"] or
            origin["device"] != "cuda" or origin["autocast_dtype"] not in {"torch.bfloat16", "torch.float16"} or
            manifest["checkpoints"].get("warning") is None):
        raise ValueError(f"Run does not match the frozen data, revision, source or CUDA plan: {run}")
    return manifest


def challenges(candidate, baseline):
    failures = []
    if candidate["ap"] - baseline["ap"] < POLICY["minimum_ap_gain"] - 1e-12:
        failures.append("label-derived AP gain below .005")
    for metric in ("text_macro_f1", "image_macro_f1"):
        if baseline[metric] - candidate[metric] > POLICY["max_macro_f1_drop_each"] + 1e-12:
            failures.append(f"{metric} drop exceeds .01")
    if baseline["image_critical_precision"] - candidate["image_critical_precision"] > .05 + 1e-12:
        failures.append("critical precision drop exceeds .05")
    if candidate["image_ece"] - baseline["image_ece"] > .02 + 1e-12:
        failures.append("image ECE increase exceeds .02")
    for metric in POLICY["require_non_decrease"]:
        if candidate[metric] + 1e-12 < baseline[metric]:
            failures.append(f"{metric} decreased")
    return failures


def choose(clean):
    """Keep the incumbent unless the challenger clears every preregistered condition."""
    incumbent = "reference" if "reference" in clean else "control"
    comparisons = []
    for candidate in ("control", "weighted"):
        if candidate == incumbent:
            continue
        anchors = ["control", incumbent] if candidate == "weighted" and incumbent == "reference" else [incumbent]
        rejected = False
        for anchor in anchors:
            failures = challenges(clean[candidate], clean[anchor])
            comparisons.append({"candidate": candidate, "against": anchor, "failures": failures})
            rejected |= bool(failures)
        if not rejected:
            incumbent = candidate
    return incumbent, comparisons


def existing_reference(dataset):
    manifest = validate_training(REFERENCE, check_last=False, check_weights=False)
    record = manifest["checkpoints"]["classification"]
    config = manifest["training_config"]
    if manifest["dataset"] != dataset:
        return None, "Processed train/dev bytes differ from the existing v2 reference."
    if (config["recipe"] != "v2" or config["seed"] != SEED or config["model"] != "multimodal" or
            config.get("image_class_weighting") or config["modality_dropout"] or config["swap_aug"] or
            config["text_model"] != TEXT_MODEL or config["no_pretrained"] or
            manifest["pretrained"]["text_revision"] not in (None, REVISION)):
        raise ValueError("Unexpected v2 reference identity")
    files = [REFERENCE / record["file"], *(REFERENCE / f"pred_val_{c}.npz" for c in CONDITIONS)]
    absent = [relative(path) for path in files if not path.is_file()]
    if absent:
        return None, "Missing v2 reference checkpoint or validation archives: " + ", ".join(absent)
    validate_checkpoint(REFERENCE, record)
    return manifest, "Available. Legacy training did not attest its tokenizer revision if recorded as null."


def source_hashes():
    names = ("final_model.py", "model_package.py", "artifacts.py", "config.py", "data.py", "evaluate.py",
             "metrics.py", "models.py", "precision.py", "prepare_data.py", "rescore.py", "rescore_report.py",
             "train.py")
    return {name: sha256(ROOT / "src" / name) for name in names}


def write_selection_report(path, scores, selected, comparisons, reference_status):
    lines = ["# Frozen validation selection", "",
             f"Selected {selected['arm']} at classification epoch {selected['checkpoint']['epoch']}.",
             "One seed (42). Warning checkpoints are retained as comparisons.", "", reference_status, "",
             *table(["Arm", "Label AP", "AUROC", "True positives at 50/60/70%", "Text macro-F1", "Image macro-F1",
                     "Critical P/R/F1", "Image ECE"],
                    [(arm, row["ap"], row["auroc"], "/".join(str(row[f"budget_{b}_tp"]) for b in BUDGETS),
                      row["text_macro_f1"], row["image_macro_f1"],
                      "/".join(render(row[f"image_critical_{m}"]) for m in ("precision", "recall", "f1")),
                      row["image_ece"]) for arm, row in scores.items()]), "", "## Guardrail decisions", ""]
    for comparison in comparisons:
        result = ", ".join(comparison["failures"]) or "all criteria met"
        lines.append(f"- {comparison['candidate']} against {comparison['against']} — {result}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def select():
    if RESULTS.exists():
        raise ValueError(f"Final selection path already exists: {RESULTS}")
    dataset = train_dev()
    runs = {arm: run for arm, (run, _) in specifications().items()}
    manifests = {arm: training_record(arm, dataset) for arm in ARMS}
    if manifests["control"]["provenance"] != manifests["weighted"]["provenance"]:
        raise ValueError("Frozen arms must share producing source, device, precision and environment")
    hashes = source_hashes()
    recorded = manifests["control"]["provenance"]["source_sha256"]
    if any(recorded.get(name) != digest for name, digest in hashes.items()):
        raise ValueError("Final training sources differ from the current release sources")
    rows, curves = rescore_runs(list(runs.values()), "all", None)
    evaluation_env = {(r["evaluation_device"], r["evaluation_precision"], r["evaluation_torch"]) for r in rows}
    expected_env = manifests["control"]["provenance"]
    if evaluation_env != {("cuda", expected_env["autocast_dtype"], expected_env["packages"]["torch"])}:
        raise ValueError("Final arms must be evaluated under the matching CUDA runtime and precision")
    reference, reference_status = existing_reference(dataset)
    if reference:
        runs["reference"], manifests["reference"] = REFERENCE, reference
        paired, paired_curves = rescore_runs([runs["control"], REFERENCE], "classification", None)
        reference_rows = [r for r in paired if r["run_id"] == REFERENCE.name]
        if {(r["evaluation_device"], r["evaluation_precision"]) for r in reference_rows} != {
                ("cuda", expected_env["autocast_dtype"])}:
            reference_status = "Existing v2 reference uses a different evaluation device or precision."
            del runs["reference"], manifests["reference"]
        else:
            rows.extend(reference_rows)
            curves.extend((row, curve) for row, curve in paired_curves if row["run_id"] == REFERENCE.name)
    clean = {arm: next(r for r in rows if r["run_id"] == run.name and r["objective"] == "classification"
                       and r["condition"] == "clean" and r["method"] == "label_derived")
             for arm, run in runs.items()}
    if any(row["ap"] is None or row["auroc"] is None for row in clean.values()):
        raise ValueError("Clean AP and AUROC must be defined for selection")
    winner, comparisons = choose(clean)
    run, manifest = runs[winner], manifests[winner]
    selected = {"arm": winner, "run_dir": relative(run), "checkpoint": manifest["checkpoints"]["classification"],
                "training_config": manifest["training_config"], "dataset": dataset,
                "training_manifest_sha256": sha256(run / "config.json"),
                "training_provenance": manifest["provenance"],
                "training_text_revision": manifest["pretrained"]["text_revision"],
                "serving_text_revision": REVISION}
    RESULTS.mkdir(parents=True)
    write_report(RESULTS / "validation", rows, curves, None, [], None)
    report = RESULTS / "selection.md"
    write_selection_report(report, clean, selected, comparisons, reference_status)
    write_json(RESULTS / "selection.json", {"schema": 1, "policy": POLICY, "policy_sha256": identity(POLICY),
               "selected": selected, "comparisons": comparisons, "validation_metrics": clean,
               "reference_status": reference_status, "source_sha256": hashes,
               "selection_report_sha256": sha256(report),
               "validation_manifest_sha256": sha256(RESULTS / "validation" / "report_manifest.json")})
    print(f"Selected {winner}. See {RESULTS / 'selection.json'}.")


def frozen_selection():
    selection = read_json(RESULTS / "selection.json")
    if (selection["schema"] != 1 or selection["policy"] != POLICY or
            selection["policy_sha256"] != identity(POLICY) or selection["source_sha256"] != source_hashes() or
            selection["selection_report_sha256"] != sha256(RESULTS / "selection.md") or
            selection["validation_manifest_sha256"] != sha256(RESULTS / "validation" / "report_manifest.json")):
        raise ValueError("Frozen selection, policy, report or source changed")
    return selection


def package():
    from transformers import AutoConfig, AutoTokenizer

    from src.data import MEAN, STD

    if PACKAGE.exists():
        raise ValueError(f"Package already exists: {PACKAGE}")
    selection = frozen_selection()
    selected = selection["selected"]
    run = ROOT / selected["run_dir"]
    if sha256(run / "config.json") != selected["training_manifest_sha256"]:
        raise ValueError("Selected training manifest changed")
    checkpoint = validate_checkpoint(run, selected["checkpoint"])
    name, revision = selected["training_config"]["text_model"], selected["serving_text_revision"]
    PACKAGE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PACKAGE.parent) as temporary:
        stage = Path(temporary) / "package"
        stage.mkdir()
        text_dir = stage / "text"
        AutoConfig.from_pretrained(name, revision=revision, local_files_only=True).save_pretrained(text_dir)
        AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True).save_pretrained(text_dir)
        shutil.copyfile(checkpoint, stage / "model.pt")
        for filename in ("selection.json", "selection.md"):
            shutil.copyfile(RESULTS / filename, stage / filename)
        files = {path.relative_to(stage).as_posix(): sha256(path)
                 for path in sorted(stage.rglob("*")) if path.is_file()}
        write_json(stage / "package.json", {
            "schema": 1, "classes": CLASSES, "label_merge": MERGE, "files": files,
            "architecture": {"text": "DistilBERT", "image": "MobileNetV3-Large", "fusion_projection": 256,
                             "heads": ["text", "image", "agree"]},
            "training_config": selected["training_config"], "policy": POLICY,
            "tokenizer": {"name": name, "revision": revision, "max_length": MAX_TEXT_LEN,
                          "cleaner": "src.prepare_data.clean_text", "missing": "empty string"},
            "image_preprocessing": {"mode": "RGB", "resize_short_edge": int(IMAGE_SIZE * 1.14),
                                    "center_crop": IMAGE_SIZE, "mean": MEAN, "std": STD,
                                    "missing": "zero tensor after normalization"},
            "environment": selected["training_provenance"], "source_sha256": selection["source_sha256"],
        })
        verify_package(stage)
        stage.rename(PACKAGE)
    print(PACKAGE)


def final_test():
    """Run exactly the frozen checkpoint and report the predeclared score for each condition."""
    from src.evaluate import evaluate_run

    output = RESULTS / "test"
    if output.exists() or TEST_WORK.exists():
        raise ValueError("A final test attempt already exists. Preserve it and inspect its status.")
    selection = frozen_selection()
    packaged = verify_package(PACKAGE)
    if sha256(PACKAGE / "selection.json") != sha256(RESULTS / "selection.json"):
        raise ValueError("Package was built from a different selection")
    selected = selection["selected"]
    if train_dev() != selected["dataset"]:
        raise ValueError("Train/dev changed since validation selection")
    # Lock the test attempt before opening any test inputs.
    cuda_preflight()
    TEST_WORK.mkdir(parents=True)
    if not (PROCESSED_DIR / "test.csv").is_file():
        command("src.prepare_data", "--splits", "test")
    dataset = dataset_metadata("test")
    if split_ids("test", 2237) & (split_ids("train") | split_ids("val")):
        raise ValueError("Official test shares tweet IDs with train/dev")
    config = selected["training_config"]
    evaluate_run(ROOT / selected["run_dir"], "test", "classification", config, selected["checkpoint"],
                 dataset, config["workers"], output_directory=TEST_WORK,
                 model_and_tokenizer=lambda device: load_package(PACKAGE, device)[:2])
    if not evaluation_complete(TEST_WORK, "test", config, selected["checkpoint"], dataset):
        raise ValueError("Frozen test evaluation failed artifact verification")
    meta = read_json(TEST_WORK / "evaluation_test.json")
    scores = []
    for condition in CONDITIONS:
        path = TEST_WORK / f"pred_test_{condition}.npz"
        if sha256(path) != meta["predictions"][condition]:
            raise ValueError(f"Test prediction hash mismatch: {path}")
        arrays = load_arrays(path)
        targets, flags = validate_predictions(arrays, condition, None)
        if condition == "clean":
            clean = targets
        if targets.keys() != clean.keys() or (condition.endswith("_missing") and targets != clean):
            raise ValueError(f"Test identities or missing-condition targets differ: {path}")
        for row, _ in score_arrays(arrays, flags, np.ones(len(targets), bool)):
            if row["method"] == "hybrid":
                scores.append({"split": "test", "seed": config["seed"], "condition": condition,
                               "checkpoint": selected["checkpoint"]["file"], **row})
    output.mkdir()
    csv_table(output / "scores.csv", scores)
    headers = ["Condition", "AP", "AUROC", "Warning P/R/F1", "Alert rate", "Text macro-F1",
               "Image macro-F1", "Critical P/R/F1", "Image ECE"]
    report = table(headers, [(r["condition"], r["ap"], r["auroc"],
                              "/".join(render(r[k]) for k in ("precision", "recall", "f1")), r["alert_rate"],
                              r["text_macro_f1"], r["image_macro_f1"],
                              "/".join(render(r[f"image_critical_{k}"]) for k in ("precision", "recall", "f1")),
                              r["image_ece"]) for r in scores])
    (output / "summary.md").write_text(
        "# Frozen final test results\n\nOne selected classification checkpoint, seed 42. "
        "Hybrid uses label-derived scores for complete inputs and learned scores for missing inputs. "
        "Alerts use strict > 0.5.\n\n" + "\n".join(report) + "\n", encoding="utf-8")
    write_json(output / "test_manifest.json", {"evaluation": meta, "selection_sha256": sha256(
        RESULTS / "selection.json"), "package_manifest_sha256": sha256(PACKAGE / "package.json"),
        "checkpoint_sha256": packaged["files"]["model.pt"], "scores_sha256": sha256(output / "scores.csv"),
        "paper_summary_sha256": sha256(output / "summary.md"), "policy": POLICY})
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan", help="print frozen arguments, paths and policy")
    actions.add_parser("data", help="prepare train/dev if both are absent, and verify them")
    for action in ("train", "validate"):
        sub = actions.add_parser(action)
        sub.add_argument("--arm", required=True, choices=ARMS)
        if action == "train":
            sub.add_argument("--resume", action="store_true")
    actions.add_parser("select", help="select from complete validation evidence")
    actions.add_parser("package", help="export verified local assets and the exact selected weights")
    test = actions.add_parser("test", help="evaluate the frozen package on the official test split")
    test.add_argument("--confirm-frozen", required=True, action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            print(json.dumps({"policy": POLICY, "arms": {
                arm: {"args": arguments(arm), "run": relative(run), "config": config,
                      "config_sha256": identity(config)}
                for arm, (run, config) in specifications().items()},
                "results": relative(RESULTS), "package": relative(PACKAGE)}, indent=2))
        elif args.action == "data":
            present = [(PROCESSED_DIR / f"{split}.csv").exists() for split in ("train", "val")]
            if not any(present):
                command("src.prepare_data", "--splits", "train", "val")
            print(json.dumps(train_dev(), indent=2))
        elif args.action in ("train", "validate"):
            check_committed_sources()
            dataset = train_dev()
            precision = cuda_preflight()
            run, _ = specifications()[args.arm]
            if args.action == "train":
                if RESULTS.exists():
                    raise ValueError("The final selection path already exists")
                command("src.train", *arguments(args.arm), *(["--resume"] if args.resume else []))
            else:
                manifest = training_record(args.arm, dataset)
                if precision != manifest["provenance"]["autocast_dtype"]:
                    raise ValueError("Validation precision differs from training")
                command("src.evaluate", "--run-dir", run, "--split", "val", "--checkpoint", "all", "--workers", 6)
        else:
            {"select": select, "package": package, "test": final_test}[args.action]()
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Final workflow blocked: {exc}\n")


if __name__ == "__main__":
    main()
