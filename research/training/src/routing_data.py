"""Official train/dev input verification for the routing experiment."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import CLASSES, MERGE, SPLIT_FILES
from src.prepare_data import clean_text

SPLITS = {"train": 13608, "val": 2237}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    part = path.with_suffix(path.suffix + ".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(raw, output, expected=None):
    """Join only official train/dev IDs, retaining every pair or failing loudly."""
    expected = SPLITS if expected is None else expected
    raw = raw.resolve()
    official, source = {}, {}
    for split in SPLITS:
        file = raw / "humanitarian" / SPLIT_FILES[split]
        source[file.relative_to(raw).as_posix()] = digest(file)
        rows = pd.DataFrame(read_json(file))[["event_name", "tweet_id", "image_id"]]
        if rows.isna().any().any():
            raise ValueError(f"Missing official identity in {split}")
        if len(rows) != expected[split] or rows["image_id"].astype(str).duplicated().any():
            raise ValueError(f"Wrong official pair count or repeated image IDs in {split}")
        official[split] = rows.astype(str)
        if (official[split] == "").any().any():
            raise ValueError(f"Empty identity in {split}")
    for key in ("tweet_id", "image_id"):
        if set(official["train"][key]) & set(official["val"][key]):
            raise ValueError(f"Train/dev share {key} values")
    files = sorted((raw / "files_individual_events").glob("*.tsv"))
    if not files:
        raise ValueError("Expected event annotation TSVs under files_individual_events/")
    wanted = set(official["train"]["image_id"]) | set(official["val"]["image_id"])
    parts = []
    for file in files:
        source[file.relative_to(raw).as_posix()] = digest(file)
        table = pd.read_csv(file, sep="\t", dtype=str, keep_default_na=False)
        parts.append(table.loc[table["image_id"].isin(wanted),
                               ["image_id", "tweet_id", "text_human", "image_human", "tweet_text", "image_path"]])
    ann = pd.concat(parts, ignore_index=True).drop_duplicates("image_id").set_index("image_id")
    data, image_hashes, content = {}, {}, {}
    for split, rows in official.items():
        frame = rows.join(ann.rename(columns={"tweet_id": "annotation_tweet_id"}), on="image_id")
        if frame.isna().any().any() or (frame["tweet_id"] != frame["annotation_tweet_id"]).any():
            raise ValueError(f"Missing or inconsistent official-pair annotation in {split}")
        for head in ("text", "image"):
            frame[head + "_label"] = frame[head + "_human"].replace(MERGE)
            if not frame[head + "_label"].isin(CLASSES).all():
                raise ValueError(f"Unexpected {head} class in {split}")
        frame["text"] = frame["tweet_text"].map(clean_text)
        frame["agree"] = (frame["text_label"] == frame["image_label"]).astype(int)
        content[split] = []
        for name in frame["image_path"]:
            if not name.strip():
                raise ValueError("Empty image path")
            path = (raw / name).resolve()
            if not path.is_relative_to(raw):
                raise ValueError("Image path escapes the dataset directory")
            if name not in image_hashes:
                with Image.open(path) as im:
                    im.verify()
                image_hashes[name] = digest(path)
            content[split].append(image_hashes[name])
        frame.insert(0, "split", split)
        data[split] = frame[["split", "event_name", "tweet_id", "image_id", "image_path",
                             "text", "text_label", "image_label", "agree"]]
    # Official content overlap is reported, with all official rows retained.
    overlap = set(content["train"]) & set(content["val"])
    shared = sum(h in overlap for h in content["val"])
    duplicates = []
    for (tweet, image), h in zip(data["val"][["tweet_id", "image_id"]].itertuples(index=False, name=None),
                                 content["val"]):
        if h in overlap:
            duplicates.append([tweet, image])
    for split, frame in data.items():
        frame.to_csv(output / f"{split}.csv", index=False, lineterminator="\n", encoding="utf-8")
    return {
        "protocol": "official train/dev, retain all pairs and existing exact image overlap",
        "classes": CLASSES, "class_order_sha256": identity(CLASSES),
        "raw_split_and_annotation_sha256": source, "image_sha256": image_hashes,
        "prepared_sha256": {s: digest(output / f"{s}.csv") for s in SPLITS},
        "pairs": {s: len(frame) for s, frame in data.items()},
        "support": {s: {h: dict(Counter(frame[h + "_label"])) for h in ("text", "image")}
                    for s, frame in data.items()},
        "train_label_inconsistent_tweets": int((data["train"].groupby("tweet_id")["text_label"].nunique() > 1).sum()),
        "exact_overlap": {"validation_pairs": shared, "unique_image_digests": len(overlap),
                          "validation_ids": duplicates},
        "validation_disagreements": int((data["val"]["agree"] == 0).sum()),
    }


def verify_data(raw, prepared, data):
    if data["classes"] != CLASSES or data["class_order_sha256"] != identity(CLASSES):
        raise ValueError("Preflight class order differs")
    for folder, files in ((raw, data["raw_split_and_annotation_sha256"]),
                          (raw, data["image_sha256"]),
                          (prepared, {f"{s}.csv": h for s, h in data["prepared_sha256"].items()})):
        for name, sha in files.items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or digest(path) != sha:
                raise ValueError(f"Input changed since preflight: {name}")
