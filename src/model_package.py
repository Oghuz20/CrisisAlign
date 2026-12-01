"""Load a portable CrisisAlign state dict and tokenizer from a verified local package."""
from pathlib import Path

from src.artifacts import read_json, sha256
from src.config import CLASSES


def verify_package(directory):
    directory = Path(directory)
    manifest = read_json(directory / "package.json")
    if manifest["schema"] != 1 or manifest["classes"] != CLASSES:
        raise ValueError("Unsupported model package or class order")
    files = manifest["files"]
    required = {"model.pt", "selection.json", "text/config.json", "text/tokenizer.json"}
    if not required <= files.keys():
        raise ValueError("Model package is incomplete")
    root = directory.resolve()
    for name, digest in files.items():
        file = directory / name
        if not file.resolve().is_relative_to(root) or sha256(file) != digest:
            raise ValueError(f"Package artifact failed verification: {name}")
    selection = read_json(directory / "selection.json")
    selected = selection["selected"]
    if (selected["checkpoint"]["sha256"] != files["model.pt"] or
            selected["training_config"] != manifest["training_config"] or
            selection["policy"] != manifest["policy"]):
        raise ValueError("Package differs from the frozen selection")
    return manifest


def load_package(directory, device="cpu"):
    """Return (model, tokenizer, manifest). Only local assets and weights-only loading are used."""
    import torch
    from transformers import AutoTokenizer

    from src.models import build_model

    directory = Path(directory)
    manifest = verify_package(directory)
    config = manifest["training_config"]
    model = build_model(config["model"], str(directory / "text"), False, config["modality_dropout"],
                        config["encoder_dropout"], config["fusion_dropout"], text_pretrained=False)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(directory / "text", local_files_only=True)
    return model.to(device).eval(), tokenizer, manifest
