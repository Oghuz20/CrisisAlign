# Historical v5 GPU workflow

This guide describes the original main v5 matrix of five configurations across seeds 42–44. Use the [controlled routing runbook](V5_IMAGE_HEAD_ROUTING_RUNBOOK.md) on this branch for the new experiment. Its train/dev preparation, run paths, and evaluation commands are separate.

Historical v5 uses BERTweet and CLIP ViT-B/16 in place of DistilBERT and MobileNetV3. It retains v4's regularization, rare image-class weighting and label-derived/hybrid warning scores. The historical launcher can rebuild data/processed using held-out image content to filter training copies when the deduplication marker is missing. The routing experiment follows its own official train/dev-only protocol.

For installation, use a virtual environment and a compatible CUDA build of PyTorch and torchvision. Check CUDA before training. RTX 50-series cards require a build that supports Blackwell. Install the remaining dependencies without replacing the CUDA wheels, as described in the routing runbook. Set up the CrisisMMD dataset using the [README](README.md). Historical full training requires a GPU, and the first run may fetch the pretrained models.

The commands below document the original v5 workflow. Use them only on an appropriately prepared historical checkout. Never run them against published result directories.

```powershell
python -m src.reproduce --quick --extra --workers 6
python -m src.reproduce --extra --workers 6
```

The historical test entry point is python -m src.reproduce --split test --extra --workers 6. Use it only after verifying completed training artifacts and obtaining authorization for the selected model. The launcher can call preparation and training if the expected markers are missing. The historical ensemble tool is python -m src.ensemble, or python -m src.ensemble --experiment v4 for v4. It reads validation and test predictions, so keep it out of the routing pilot.

Historical outputs live in runs/v5/ and report/figures/v5/. Share small reports through Git and preserve checkpoint and prediction files in team artifact storage. The historical batch-size and worker overrides apply only to historical runs. The controlled experiment freezes both settings.
