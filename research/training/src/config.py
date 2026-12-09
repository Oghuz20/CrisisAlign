"""Project-wide paths, label set and defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "CrisisMMD"                     # hf download QCRI/CrisisMMD ... --local-dir CrisisMMD
EVENTS_DIR = RAW_DIR / "files_individual_events"
SPLIT_DIR = RAW_DIR / "humanitarian"             # official split: train.json / dev.json / test.json
PROCESSED_DIR = ROOT / "data" / "processed"
# v1: first full GPU run            -> runs/<run>/,    report/figures/
# v2: 5 epochs, patience 2, label smoothing 0.1, head dropout 0.3, + swap augmentation
#                                    -> runs/v2/,       report/figures/v2/
# v3: v2 + stronger regularisation inside the networks (encoder dropout 0.2,
#     fusion dropout 0.2, weight decay 0.05)
#                                    -> runs/v3/,       report/figures/v3/
# v4: v3 + rare-class weights on the image-label loss (capped inverse square root)
#     + train copies of validation/test images removed (prepare_data)
#     + warning scores from the label heads and the post-level decision (metrics.py)
#                                    -> runs/v4/,       report/figures/v4/
# v5: v4 + stronger pretrained encoders: BERTweet (trained on tweets) for the caption and the
#     CLIP ViT-B/16 vision encoder for the image (MobileNetV3 and DistilBERT in v1-v4)
#                                    -> runs/v5/,       report/figures/v5/
EXPERIMENT = "v5"
ENCODER_DROPOUT = 0.2     # DistilBERT dropout and attention dropout (default 0.1)
FUSION_DROPOUT = 0.2      # dropout after each modality projection and before the image head
# Image-label loss weights: sqrt(mean class count / class count), clipped to [0.75, 1.5].
# The image head predicts the critical class too rarely (55-79 times for 101 test images in v2).
IMAGE_CLASS_WEIGHTS = True
CLASS_WEIGHT_RANGE = (0.75, 1.5)
# Train images that are copies of a validation/test image are removed from train
# (same file, or 64-bit difference hash at most this many bits apart: resized, re-encoded,
# cropped or watermarked copies). About 9% of test images had such a copy in train.
DEDUP_MAX_DISTANCE = 3
RUNS_DIR = ROOT / "runs" / EXPERIMENT
FIG_DIR = ROOT / "report" / "figures" / EXPERIMENT

# Official splits (tweet-level, no tweet appears in two splits).
SPLIT_FILES = {"train": "train.json", "val": "dev.json", "test": "test.json"}

# Five humanitarian classes: minority classes merged as in the CrisisMMD baseline.
MERGE = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}
CLASSES = [
    "affected_individuals",
    "infrastructure_and_utility_damage",
    "not_humanitarian",
    "other_relevant_information",
    "rescue_volunteering_or_donation_effort",
]
CRITICAL_CLASS = "affected_individuals"          # missing these posts is the costliest error
NOT_RELEVANT_CLASS = "not_humanitarian"
GENERAL_CLASS = "other_relevant_information"     # catch-all: yields to a specific class

TEXT_MODEL = "vinai/bertweet-base"              # v1-v4: "distilbert-base-uncased"
IMAGE_MODEL = "openai/clip-vit-base-patch16"     # v1-v4: "mobilenet_v3_large"
CLIP_DROPOUT = 0.1        # dropout inside the CLIP vision transformer (CLIP default 0.0)
IMAGE_SIZE = 224
MAX_TEXT_LEN = 64
