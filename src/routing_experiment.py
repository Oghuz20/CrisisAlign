"""Run the fixed, validation-only v5 image-head routing experiment."""
import argparse
import hashlib
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import CLASSES, CLASS_WEIGHT_RANGE, IMAGE_MODEL, IMAGE_SIZE, MAX_TEXT_LEN, ROOT, TEXT_MODEL
from src.data import CLIP_MEAN, CLIP_STD, CONDITIONS, apply_condition
from src.metrics import evaluate_outputs
from src.models import build_model, param_groups
from src.routing_data import SPLITS, digest, identity, prepare, read_json, verify_data, write_json
from src.routing_report import classification, decision, differences, endpoints, loaded_pair, prediction_arrays
from src.train import (AGREE_WEIGHT, class_weights, loss_components, make_loader, plot_curve, predict,
                       selection_score, set_seed, to_device)

ARMS = {"control": "fused", "treatment": "image_first"}
SEEDS = (42, 43, 44)
RECIPE = {
    "model": "multimodal", "text_model": TEXT_MODEL, "image_model": IMAGE_MODEL,
    "modality_dropout": .30, "swap_aug": 0., "batch_size": 32, "workers": 6,
    "lr_text": 2e-5, "lr_image": 1e-5, "lr_head": 1e-3, "weight_decay": .05,
    "label_smoothing": .1, "agree_weight": AGREE_WEIGHT, "class_weight_clip": list(CLASS_WEIGHT_RANGE),
    "epochs": 5, "patience": 2, "selection_min_delta": .0001,
    "warmup": .06, "clip_grad": 1., "precision": "cuda-bfloat16",
    "selection": "mean validation text/image macro-F1",
}
PREPROCESSING = {
    "cleaner": "main v5 clean_text + BERTweet placeholder mapping",
    "max_text_length": MAX_TEXT_LEN, "image_size": IMAGE_SIZE, "image_mode": "RGB",
    "image_mean": CLIP_MEAN, "image_std": CLIP_STD, "train_resized_crop_scale": [.7, 1],
    "train_horizontal_flip": .5, "train_color_jitter": [.2, .2, .2],
    "validation_resize_short_edge": int(IMAGE_SIZE * 1.14), "interpolation": "torchvision default bilinear",
    "ordered": "original split order; seeded training shuffle; ordered validation; same seed for swap donors",
}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def source_record():
    if git("status", "--porcelain", "--", "src", "requirements.txt", "V5_IMAGE_HEAD_ROUTING_RUNBOOK.md"):
        raise ValueError("Commit reviewed experiment code before preflight or GPU execution")
    return {"commit": git("rev-parse", "HEAD"), "sha256": {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [*sorted((ROOT / "src").glob("*.py")), ROOT / "requirements.txt",
                  ROOT / "V5_IMAGE_HEAD_ROUTING_RUNBOOK.md"]}}


def environment():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native CUDA BF16 is required for this matched v5 experiment")
    device = torch.cuda.current_device()
    probe = torch.ones((4, 4), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if (probe @ probe).dtype != torch.bfloat16:
            raise ValueError("CUDA BF16 smoke check failed")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: version(p) for p in ("torch", "torchvision", "transformers", "numpy",
                         "pandas", "scikit-learn", "pillow", "ftfy", "huggingface_hub",
                         "tokenizers", "safetensors", "emoji")},
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device), "capability": list(torch.cuda.get_device_capability(device)),
            "visible_devices": torch.cuda.device_count(), "active_device": device, "autocast_dtype": "bfloat16"}


def snapshot(repo, revision):
    api = HfApi()
    info = api.model_info(repo, revision=revision)
    filenames = {item.rfilename for item in info.siblings}
    weight = "model.safetensors" if "model.safetensors" in filenames else "pytorch_model.bin"
    if not info.sha or weight not in filenames:
        raise ValueError(f"Cannot resolve a supported single-file pretrained snapshot for {repo}")
    patterns = ["config.json", "tokenizer*.json", "special_tokens_map.json", "added_tokens.json",
                "vocab.*", "bpe.codes", "merges.txt", "dict.txt", weight]
    directory = Path(snapshot_download(repo, revision=info.sha, allow_patterns=patterns))
    return {"repo": repo, "revision": info.sha, "local_snapshot": str(directory),
            "sha256": {p.relative_to(directory).as_posix(): digest(p)
                       for p in sorted(directory.rglob("*")) if p.is_file()}}


def config(arm, seed):
    return {**RECIPE, "seed": seed, "image_head_routing": ARMS[arm]}


def initialize(receipt, cfg):
    # Cache paths contain the repo names (used by the existing CLIP/BERTweet preprocessing).
    paths = {key: value["local_snapshot"] for key, value in receipt["pretrained"].items()}
    tokenizer = AutoTokenizer.from_pretrained(paths["text"], local_files_only=True)
    if "bertweet" not in str(tokenizer.name_or_path).lower() or "clip" not in paths["image"].lower():
        raise ValueError("Local snapshot paths do not activate the expected preprocessing")
    model = build_model("multimodal", paths["text"], modality_dropout=cfg["modality_dropout"],
                        image_model=paths["image"], image_head_routing=cfg["image_head_routing"])
    return model, tokenizer


def model_identity(model):
    result = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        result.update(key.encode())
        result.update(str(tensor.shape).encode())
        result.update(str(tensor.dtype).encode())
        result.update(memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return result.hexdigest()


def preflight(raw, directory, text_revision, image_revision):
    if directory.exists():
        raise ValueError(f"Preflight already exists: {directory}")
    source, env = source_record(), environment()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "preflight"
        stage.mkdir()
        data = prepare(raw, stage)
        if data["validation_disagreements"] != 1223 or data["support"]["val"]["image"].get("affected_individuals") != 87:
            raise ValueError("Official dev supports differ from the frozen comparison")
        train = pd.read_csv(stage / "train.csv", keep_default_na=False)
        receipt = {"source": source, "environment": env, "data": data,
                   "data_sha256": identity(data), "dataset_root": str(raw),
                   "recipe": RECIPE, "recipe_sha256": identity(RECIPE),
                   "preprocessing": PREPROCESSING, "preprocessing_sha256": identity(PREPROCESSING),
                   "image_class_weights": class_weights(train["image_label"]),
                   "pretrained": {"text": snapshot(TEXT_MODEL, text_revision),
                                  "image": snapshot(IMAGE_MODEL, image_revision)}}
        model, tokenizer = initialize(receipt, config("control", 42))
        from src.data import Collator
        sample = Collator(tokenizer, MAX_TEXT_LEN)._text("URL @user")
        if sample != "HTTPURL @USER" or not tokenizer(sample)["input_ids"] or not all(
                p.requires_grad for p in model.parameters()):
            raise ValueError("Pretrained encoder or tokenizer preflight failed")
        del model, tokenizer
        write_json(stage / "preflight.json", receipt)
        stage.rename(directory)
    print(f"Frozen preflight: {directory} | train/dev {data['pairs']} | exact dev-image overlap {data['exact_overlap']['validation_pairs']}")


def load_preflight(directory, *, gpu):
    receipt = read_json(directory / "preflight.json")
    if (receipt["source"] != source_record() or receipt["recipe_sha256"] != identity(RECIPE) or
            receipt["preprocessing_sha256"] != identity(PREPROCESSING) or
            receipt["data_sha256"] != identity(receipt["data"])):
        raise ValueError("Source, recipe, data identity or preprocessing changed since preflight")
    verify_data(Path(receipt["dataset_root"]), directory, receipt["data"])
    if gpu:
        if receipt["environment"] != environment():
            raise ValueError("GPU/software environment differs from the frozen preflight")
        for model in receipt["pretrained"].values():
            for name, sha in model["sha256"].items():
                if digest(Path(model["local_snapshot"]) / name) != sha:
                    raise ValueError(f"Pretrained snapshot differs: {model['repo']} / {name}")
    return receipt


def load_frame(directory, split):
    if split not in SPLITS:
        raise ValueError("Only official train/dev inputs are permitted")
    return pd.read_csv(directory / f"{split}.csv", dtype={"tweet_id": str, "image_id": str},
                       keep_default_na=False)


def loader(frame, receipt, tokenizer, training, generator=None):
    return make_loader(frame, "multimodal", tokenizer, RECIPE["batch_size"] * (1 if training else 2),
                       training, RECIPE["workers"], generator, image_model=IMAGE_MODEL,
                       raw_dir=Path(receipt["dataset_root"]))


def run_path(runs, arm, seed):
    return runs / f"{arm}_seed{seed}"


def train(prepared, runs, receipt, arm, seed):
    directory = run_path(runs, arm, seed)
    if directory.exists():
        raise ValueError(f"Run directory already exists: {directory}")
    cfg, device = config(arm, seed), torch.device("cuda")
    set_seed(seed)
    model, tokenizer = initialize(receipt, cfg)
    original_weights = model_identity(model)
    model = model.to(device)
    tr = load_frame(prepared, "train")
    weights = class_weights(tr["image_label"])
    if weights != receipt["image_class_weights"]:
        raise ValueError("Image class support changed since preflight")
    image_weight = torch.tensor([weights[c] for c in CLASSES], device=device, dtype=torch.float32)
    training = loader(tr, receipt, tokenizer, True, torch.Generator().manual_seed(seed))
    dev = loader(load_frame(prepared, "val"), receipt, tokenizer, False)
    optimizer = torch.optim.AdamW(param_groups(model, cfg["lr_text"], cfg["lr_image"], cfg["lr_head"],
                                              cfg["weight_decay"]))
    total = len(training) * cfg["epochs"]
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * cfg["warmup"]), total)
    directory.mkdir(parents=True)
    started = {"config": cfg, "config_sha256": identity(cfg), "data_sha256": receipt["data_sha256"],
               "preflight_sha256": digest(prepared / "preflight.json"), "initial_state_sha256": original_weights,
               "source": receipt["source"], "environment": receipt["environment"],
               "image_class_weights": weights,
               "pretrained": {k: {n: x[n] for n in ("repo", "revision", "sha256")}
                              for k, x in receipt["pretrained"].items()}}
    write_json(directory / "started.json", started)
    history, best, best_epoch, stale = [], -1., None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        count, train_loss = 0, dict.fromkeys(("text", "image", "agree"), 0.)
        model.train()
        for b in training:
            b = to_device(b, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b)
            losses = loss_components(out, b, cfg["label_smoothing"], image_weight)
            optimizer.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
            optimizer.step()
            schedule.step()
            n = len(b["agree"])
            count += n
            for key, loss in losses.items():
                train_loss[key] += loss.item() * n
        val_components = {}
        outs, targets, val_loss = predict(model, dev, device, True, components=val_components)
        metrics = evaluate_outputs(outs, targets)
        score = selection_score(metrics)
        critical = classification(outs["image"], targets["image_label"])
        all_metrics = metrics["all"]
        train_avg = {k: v / count for k, v in train_loss.items()}
        row = {"epoch": epoch, "train_loss": sum(train_avg.values()), "val_loss": val_loss,
               "val_macro_f1": score, "val_text_macro_f1": all_metrics["text"]["macro_f1"],
               "val_image_macro_f1": all_metrics["image"]["macro_f1"],
               "val_learned_ap": all_metrics["warning"]["conflict_ap"],
               "val_label_ap": all_metrics["warning_labels"]["conflict_ap"],
               **{f"train_{k}_loss": v for k, v in train_avg.items()},
               **{f"val_{k}_loss": v for k, v in val_components.items()},
               **{f"val_{k}": critical[k] for k in ("critical_precision", "critical_recall", "critical_f1")},
               "seconds": round(time.monotonic() - start)}
        if not all(np.isfinite(x) for x in row.values()):
            raise ValueError(f"Non-finite epoch metrics in {directory}; preserve the partial run")
        if score > best + cfg["selection_min_delta"]:
            best, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), directory / "best.tmp")
            (directory / "best.tmp").replace(directory / "best.pt")
        else:
            stale += 1
        history.append(row)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{arm} seed {seed} epoch {epoch}: dev macro-F1 {score:.4f}, loss {val_loss:.4f}", flush=True)
        if stale >= cfg["patience"]:
            break
    plot_curve(pd.DataFrame(history), directory / "learning_curve.png")
    write_json(directory / "training.json", {**started, "best_epoch": best_epoch, "best_score": best,
               "checkpoint_sha256": digest(directory / "best.pt"), "history_sha256": digest(directory / "history.csv")})


def validate(prepared, runs, receipt, arm, seed):
    directory = run_path(runs, arm, seed)
    dest = directory / "validation"
    if dest.exists():
        raise ValueError(f"Validation already exists: {dest}")
    fit = read_json(directory / "training.json")
    if (fit["config"] != config(arm, seed) or fit["preflight_sha256"] != digest(prepared / "preflight.json") or
            fit["checkpoint_sha256"] != digest(directory / "best.pt") or
            fit["history_sha256"] != digest(directory / "history.csv")):
        raise ValueError("Validation blocked by mismatched training artifacts")
    device = torch.device("cuda")
    model, tokenizer = initialize(receipt, fit["config"])
    model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    base = load_frame(prepared, "val")
    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary) / "validation"
        stage.mkdir()
        files = {}
        for condition in CONDITIONS:
            frame = apply_condition(base, condition, seed, record_donors=True)
            outs, targets, _ = predict(model, loader(frame, receipt, tokenizer, False), device, True)
            arrays = prediction_arrays(base, frame, outs, targets, fit["checkpoint_sha256"], receipt["data_sha256"])
            path = stage / f"pred_val_{condition}.npz"
            np.savez_compressed(path, **arrays)
            files[condition] = digest(path)
        write_json(stage / "manifest.json", {"split": "val", "training_manifest_sha256": digest(directory / "training.json"),
                   "checkpoint_sha256": fit["checkpoint_sha256"], "data_sha256": receipt["data_sha256"],
                   "predictions": files})
        stage.rename(dest)
    print(dest)


def paired(prepared, runs, receipt, seed):
    return loaded_pair(run_path(runs, "control", seed), run_path(runs, "treatment", seed),
                       receipt["data_sha256"], digest(prepared / "preflight.json"), SPLITS["val"], seed)


def numeric_results(record, prefix=""):
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from numeric_results(value, name + ".")
        elif isinstance(value, (float, int)):
            yield name, value


def aggregate(rows):
    return {k: {"mean": float(np.mean([row[k] for row in rows])),
                "sample_sd": float(np.std([row[k] for row in rows], ddof=1)) if len(rows) > 1 else None}
            for k in rows[0]}


def report(prepared, runs, receipt, report_dir, all_seeds):
    seeds = SEEDS if all_seeds else SEEDS[:1]
    cases = {s: paired(prepared, runs, receipt, s) for s in seeds}
    deltas = {s: differences(value) for s, value in cases.items()}
    verdict = decision(list(deltas.values()))
    inputs = {f"{arm}_seed{s}": {
        "training": read_json(run_path(runs, arm, s) / "training.json"),
        "validation": read_json(run_path(runs, arm, s) / "validation" / "manifest.json")}
        for s in seeds for arm in ARMS}
    metrics, all_deltas = {}, {}
    for condition in CONDITIONS:
        values = {arm: [dict(numeric_results(result[condition][arm])) for result in cases.values()]
                  for arm in ARMS}
        metrics[condition] = {arm: aggregate(rows) for arm, rows in values.items()}
        paired_rows = [{k: b[k] - a[k] for k in a} for a, b in
                       zip(values["control"], values["treatment"], strict=True)]
        all_deltas[condition] = {"per_seed": dict(zip(seeds, paired_rows, strict=True)),
                                 "summary": aggregate(paired_rows)}
    paired_summary = aggregate(list(deltas.values()))
    value = {"split": "val", "seeds": list(seeds), "decision": verdict,
             "data_sha256": receipt["data_sha256"], "preflight_sha256": digest(prepared / "preflight.json"),
             "data_summary": {k: v for k, v in receipt["data"].items() if k not in
                              ("image_sha256", "raw_split_and_annotation_sha256", "exact_overlap")},
             "exact_overlap_validation_pairs": receipt["data"]["exact_overlap"]["validation_pairs"],
             "inputs": inputs, "per_seed": cases, "per_condition_metrics": metrics,
             "per_condition_deltas": all_deltas, "clean_deltas": deltas,
             "clean_delta_summary": paired_summary}
    stem = "seeds42-44" if all_seeds else "pilot42"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{stem}.json"
    if path.exists():
        if identity(read_json(path)) != identity(value):
            raise ValueError(f"Report already exists with different contents: {path}")
    else:
        write_json(path, value)
    lines = ["# V5 image-head routing validation", "", f"Decision: **{verdict}**.", "",
             "| Seed | Endpoint | Control | Treatment | Difference |",
             "| --- | --- | ---: | ---: | ---: |"]
    for seed, result in cases.items():
        control, treatment = (endpoints(result["clean"][arm]) for arm in ARMS)
        lines.extend(f"| {seed} | {key} | {control[key]:.4f} | {treatment[key]:.4f} "
                     f"| {deltas[seed][key]:+.4f} |" for key in control)
    lines += ["", f"Full validation metrics, stress cases, confusion matrices and hashes: [{path.name}]({path.name})."]
    markdown = path.with_suffix(".md")
    body = "\n".join(lines) + "\n"
    if markdown.exists() and markdown.read_text(encoding="utf-8") != body:
        raise ValueError(f"Report already exists with different contents: {markdown}")
    if not markdown.exists():
        markdown.write_text(body, encoding="utf-8")
    print(f"{verdict} | {path}")
    for key, v in paired_summary.items():
        print(f"  {key}: {v['mean']:+.4f}", end="")
        print(f" (sample SD {v['sample_sd']:.4f})" if v['sample_sd'] is not None else "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/v5_image_head_routing")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/v5_image_head_routing")
    cmds = parser.add_subparsers(dest="action", required=True)
    pf = cmds.add_parser("preflight")
    pf.add_argument("--dataset", type=Path, required=True)
    for head in ("text", "image"):
        pf.add_argument(f"--{head}-revision", default="main")
    for action in ("train", "validate"):
        p = cmds.add_parser(action)
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    compare = cmds.add_parser("compare")
    compare.add_argument("--all-seeds", action="store_true")
    compare.add_argument("--report-dir", type=Path, default=ROOT / "report/v5_image_head_routing")
    args = parser.parse_args(argv)
    prepared, runs = args.prepared.resolve(), args.runs.resolve()
    try:
        if args.action == "preflight":
            preflight(args.dataset.resolve(), prepared, args.text_revision, args.image_revision)
            return
        fit = args.action in ("train", "validate")
        receipt = load_preflight(prepared, gpu=fit)
        if (fit and args.seed != 42) or (not fit and args.all_seeds):
            if decision([differences(paired(prepared, runs, receipt, 42))]) != "continue":
                raise ValueError("Seed-42 pilot does not meet the frozen continuation rule")
        if fit:
            {"train": train, "validate": validate}[args.action](prepared, runs, receipt, args.arm, args.seed)
        else:
            report(prepared, runs, receipt, args.report_dir.resolve(), args.all_seeds)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"Routing experiment blocked: {err}\n")


if __name__ == "__main__":
    main()
