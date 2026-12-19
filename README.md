# CrisisAlign

Disaster captions and images can describe different humanitarian situations. CrisisAlign classifies each modality and ranks pairs for human review when the humanitarian labels may differ. The questions are whether fusion helps each classifier, whether removing direct caption features helps image recognition on conflicting pairs, and which score detects the most disagreements at fixed review workloads. This is a research demonstration. Categorical disagreement does not establish factual contradiction or misinformation.

CrisisMMD v2 provides the official tweet-image splits. The five classes are affected individuals, infrastructure and utility damage, not humanitarian, other relevant information, and rescue, volunteering or donation effort. The selected model combines BERTweet-base and the CLIP ViT-B/16 vision encoder, using two 256-dimensional projections, late fusion, two category heads and an agreement head. The released checkpoint is the **fused v5 control, modality dropout .30, seed 43, classification epoch 4**. Complete-input ranking uses one minus the dot product of the two class distributions.

## Results and limitations

| Population | Pairs | Text macro-F1 | Image macro-F1 | Disagreement AP | Hits at 60% review |
|---|---:|---:|---:|---:|---:|
| Development (selection population) | 2,237 | .7049 | .7643 | .8484 | 1,029 |
| Official held-out test | 2,237 | .6821 | .7641 | .8556 | 1,052 |
| Test excluding exact training-image overlaps | 2,176 | .6831 | .7667 | .8528 | 1,019 |

The full test found 1,052 of 1,267 disagreements at 60% workload, compared with 760 expected under random review. The affected-individuals image class had 58 hits in 101 cases, with .699 precision and .6304 F1. The secondary test population excludes 61 pairs spanning 46 exact train-image file hashes. Near duplicates were not assessed. [Official test summary](docs/results/official_test/official_test_summary.md) · [Workload table](docs/results/official_test/official_test_review_budget.csv) · [Model card](docs/MODEL_CARD.md)

Standalone BERTweet, standalone CLIP and their independent pair are historical baselines. Plain fusion, modality dropout, caption swapping and encoder upgrades are tracked across historical versions. In the matched three-seed routing study, removing direct caption features improved image F1 on conflicting posts by .0284, but hurt agreeing pairs and failed the overall success criteria. The fused control retained the better balance of image classification, rare-class recognition and review yield. Cross-protocol historical comparisons are descriptive. [Original routing comparison](runs/routing/comparison.md) · [Run inventory](runs/README.md)

## Reproduce the selected model

Use Python 3.13.5 for the verified CPU setup. Install the pinned dependencies and obtain CrisisMMD v2 from the [dataset distribution](https://huggingface.co/datasets/QCRI/CrisisMMD). Obtain the seed-43 checkpoint from [v1.0.0](https://github.com/Oghuz20/CrisisAlign/releases/tag/v1.0.0) and put it in model/local. Copy the verified development evidence ZIP to a private location. It contains the prepared dev rows and provenance, with member names and hashes specified in the [research guide](research/README.md).

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
python -m pip install .
python -m crisisalign.fetch_assets model/local
python -B research/reproduce_dev.py infer --dataset $dataset --analysis-zip $evidence --bundle model/local
```

Set the two PowerShell variables to the dataset directory and evidence ZIP. The last command runs inference on all 2,237 development pairs and prints metrics. Use the separate saved-logit mode for exact reproduction of the recorded GPU development metrics. [Research setup and source](research/README.md) · [Bundle layout](model/README.md) · [Python integration](docs/INTEGRATION_GUIDE.md)

The [official evaluator](evaluation/official_test/) is separately gated and is not invoked by development reproduction. The [unsigned approval template](evaluation/official_test/approval.template.json) binds the frozen policy and source hashes.

## Research history

[Historical v1-v5](https://github.com/Oghuz20/CrisisAlign/tree/research/historical-main) · [Matched routing experiment](https://github.com/Oghuz20/CrisisAlign/tree/experiment/v5-image-head-routing) · [Earlier v2/v3 ablations](https://github.com/Oghuz20/CrisisAlign/tree/fix/overfitting-analysis).

## Course deliverables

- IEEE-style report: [report/report.pdf](report/report.pdf) and its LaTeX source [report/report.tex](report/report.tex).
- 15-minute defense slides: [presentation/presentation.pdf](presentation/presentation.pdf).
- Presenter preparation: [presentation/speaker_notes.md](presentation/speaker_notes.md).
- Contribution report: [contribution_report.pdf](contribution_report.pdf). This file is a working draft until all five members confirm their own statements and agree to the table.

## Local application

The frontend and backend live in [application](application/README.md). Follow its short guide to run CrisisAlign locally.
