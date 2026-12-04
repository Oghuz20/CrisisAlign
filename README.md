# When Images and Text Disagree: Disaster Tweets (DLE-AI-202 Final Project, Track 2)

## Controlled v5 routing experiment

Use the [v5 image-head routing runbook](V5_IMAGE_HEAD_ROUTING_RUNBOOK.md) to
run the matched control and treatment from official train/dev data. The
historical commands below describe the original v1–v5 results.

Multimodal classification of disaster tweets (CrisisMMD v2.0). One late-fusion
model (DistilBERT + MobileNetV3) predicts three things for every tweet-image pair:

1. the humanitarian category of the **text** (5 classes),
2. the humanitarian category of the **image** (5 classes),
3. a **conflict warning**: caption and image tell different stories.

Research question: what happens when captions are missing, misleading or
inconsistent with the images, compared with text-only and image-only models,
and does modality dropout during training make the model more robust?

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data
CrisisMMD v2.0 (CC BY-NC-SA 4.0), about 1.9 GB:
```bash
hf download QCRI/CrisisMMD --repo-type dataset --local-dir CrisisMMD
```
Official humanitarian split (tweet-level): train 13,608 / validation 2,237 / test 2,237 pairs.
The split is by tweet, but the same picture is often posted in several tweets: 9% of test
images had an identical or near-identical copy (resized, re-encoded, cropped, watermarked) in
train. `prepare_data` removes these copies from train (about 555 pairs, 4%; 64-bit difference
hash, at most 3 bits apart, checked by eye); validation and test stay as published.
Text and image labels come from `files_individual_events/*.tsv`; 8 categories are merged into 5.

## Versions
- **v1** (`runs/<run>/`, `report/figures/`): first full run, 8 epochs, no label smoothing, 4 models.
- **v2** (`runs/v2/`, `report/figures/v2/`): against overfitting (5 epochs, patience 2, label smoothing 0.1,
  head dropout 0.3) and a fifth model with swap augmentation for the conflict warning.
  Model choices are made on validation; the test split is evaluated once.
- **v3** (`runs/v3/`, `report/figures/v3/`): v2 + stronger regularisation inside the networks
  (DistilBERT dropout and attention dropout 0.2, fusion dropout 0.2, weight decay 0.05).
  Result: the rise of validation loss after its minimum fell from 0.13 to 0.04 (multimodal) and
  from 0.05 to 0.01 (modality dropout); accuracy unchanged (image macro-F1 0.70, text 0.69).
- **v4** (`runs/v4/`, `report/figures/v4/`): v3 + rare-class weights on the image-label loss (sqrt(mean count / class count), clipped to
  [0.75, 1.5]) because the image head predicted `affected_individuals` too rarely, and two extra
  conflict-warning scores reported next to the learned agree head: **labels** (the model's own text
  and image label heads compared, 1 - sum p_text * p_image) and **hybrid** (learned head when a
  modality is missing, labels otherwise). On the v2 test predictions the labels score already
  matches the text+image pair baseline (AUROC 0.825-0.828 vs 0.825), while the learned head
  reaches 0.78. Full training refuses to fall back to the CPU silently (`--device cpu` to force).
  Post-level decision on top of the two label heads: both not humanitarian -> not humanitarian;
  only one side relevant -> its class; same class -> that class; "other relevant information"
  against a specific class -> the specific class; two different specific classes -> **ask a
  person**. Reported with the share of posts asked, how well asking hits the truly ambiguous
  posts, and the accuracy of the automatic decisions.
- **v4 + ensemble and critical alert** (`src/ensemble.py`, no training): the three seeds of each
  model are combined by averaging their probabilities, and a critical alert flags a post when
  max(P_text, P_image) of `affected_individuals` reaches a threshold chosen on validation for
  80% or 90% recall. On v4 test (modality dropout model): image macro-F1 0.710 -> 0.720, text
  0.682 -> 0.689, warning AUROC 0.826 -> 0.831; critical posts found 62% (argmax) -> 78% / 88%
  with precision 0.69 -> 0.54 / 0.38. Swap tests are not combined (their partners differ by seed).
- **v5** (`runs/v5/`, `report/figures/v5/`): v4 with stronger pre-trained encoders. Caption:
  BERTweet (`vinai/bertweet-base`, RoBERTa pre-trained on English tweets; URL / @user mapped to
  its HTTPURL / @USER tokens). Image: the CLIP ViT-B/16 vision encoder
  (`openai/clip-vit-base-patch16`, CLIP colour normalisation, internal dropout 0.1, learning rate
  1e-5). ~220 M parameters for the multimodal model (v4: 71 M). Everything else as in v4.
  Older runs keep their encoders: `config.json` records `text_model` and `image_model`.

## Reproduce
```bash
python -m src.reproduce --quick        # ~10-minute check that every step runs (CPU)
python -m src.reproduce                # all v5 runs (5 models x 3 seeds), evaluated on validation; GPU needed
python -m src.reproduce --split test   # final test numbers, once (also runs src.ensemble)
python -m src.ensemble                 # ensemble + critical alert alone, from saved predictions (--experiment v4 for v4)
```
Tables: `runs/v5/summary_<split>.md`, `runs/v5/ensemble/summary_test.md`. Figures: `report/figures/v5/`.

## Code
| File | Step |
|---|---|
| `src/prepare_data.py` | official split + separate text/image labels, 5 classes, agreement, text cleaning |
| `src/data.py` | dataset, transforms, stress-test conditions |
| `src/models.py` | text-only, image-only, late fusion with modality dropout |
| `src/train.py` | training, early stopping, learning curves, resumable |
| `src/evaluate.py` | clean / text missing / image missing / text swapped / image swapped |
| `src/metrics.py` | macro-F1, critical-class recall, calibration (ECE), conflict-warning F1 / AUROC |
| `src/report.py`, `src/reproduce.py` | summary tables, figures, one-command pipeline |
