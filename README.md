# CrisisAlign v5

CrisisAlign predicts five humanitarian categories separately for a disaster caption and image. Its warning ranks pairs whose predicted categories are likely to differ. It supports research demonstrations and human review of humanitarian labels. It does not verify factual claims or misinformation.

The selected model is **BERTweet-base + CLIP ViT-B/16, fused routing control, seed 43, classification epoch 4**. Training used modality dropout of 0.30. Validation on 2,237 pairs yielded image macro-F1 **0.7643**, **55/87** affected-individuals image detections, **1,029/1,223** disagreements found at 60% review workload, and image ECE **0.0250**. These figures are development results.

## Install and load

CPU inference was verified on Python 3.13.5 with PyTorch 2.11.0+cpu, torchvision 0.26.0+cpu, and Transformers 5.24.0. Install PyTorch and torchvision for your platform, then install this package.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
python -m pip install .
```

See the [integration guide](docs/INTEGRATION_GUIDE.md) for bundle retrieval, hash checks, input handling, service integration and real-checkpoint tests. See the [model card](docs/MODEL_CARD.md) and [reproducibility notes](docs/REPRODUCIBILITY.md) for provenance and scope.

```python
from crisisalign.inference import CrisisAlign

model = CrisisAlign("model/local", device="cpu")
result = model.predict("Rescue volunteers arrived after the flood.", "example.jpg")
```

Initialization verifies the original checkpoint and all five local config/tokenizer assets. Runtime performs local-only inference. Set device to `cuda` for a supported CUDA environment. Output includes both category distributions, labels, agreement and disagreement scores, and modality availability and prediction basis.

## Frozen official evaluation

The [evaluation scripts](evaluation/official_test/) measure five-class humanitarian classification, calibration, and disagreement ranking on the official CrisisMMD v2 test split. They identify the selected v5 seed-43 checkpoint and require an approved split digest. The [unsigned template](evaluation/official_test/approval.template.json) binds the policy to byte-exact evaluator sources and canonical release-file hashes. The [development metrics](evaluation/official_test/development_metrics.json) are provided separately from held-out results.

The evaluator joins each split row to its annotation by event, tweet ID, and exact image path. Retweet aliases retain the official split ID and use the uniquely referenced annotation. Missing or ambiguous references fail before model initialization. Any evaluation approval issued against an earlier evaluator digest must be renewed against the current unsigned template.

## Official test results

Independent evaluation of the frozen model on the official CrisisMMD v2 test split (2,237 pairs), run once:

- Image macro-F1: 0.7641
- Text macro-F1: 0.6821
- Disagreement AP: 0.8556
- Disagreement recall at 60% review budget: 83.0%

Details: [model card](docs/MODEL_CARD.md), [summary](docs/results/official_test/official_test_summary.md), [development vs test](docs/results/official_test/validation_vs_test.svg), [image overlap](docs/results/official_test/official_test_overlap.md).
