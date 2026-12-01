# Historical v2 GPU training guide

This guide reproduces six historical v2 runs. It trains plain multimodal fusion
and caption swap at probability 0.25, each with seeds 42, 43 and 44. Results go
to runs/disagreement/v2/ and report/generated/. Use the [final model training
runbook](FINAL_MODEL_TRAINING_RUNBOOK.md) for the submission model.

## 1. Get the code

Clone the repository and switch to the feature branch.

```powershell
git clone https://github.com/Oghuz20/CrisisAlign.git
cd CrisisAlign
git switch fix/overfitting-analysis
```

If the repository is already cloned, check that your working tree is clean
before switching branches and pulling the latest changes.

```powershell
git fetch origin
git switch fix/overfitting-analysis
git pull --ff-only
```

## 2. Set up a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

## 3. Install the CUDA build of PyTorch first

Use the [official PyTorch installer](https://pytorch.org/get-started/locally/)
to choose the CUDA build and its matching torchvision package. Verify that the
installed build supports your GPU. RTX 50-series Blackwell cards such as the
RTX 5070 Ti need CUDA 12.8 or newer. An older build may report
"no kernel image is available".

## 4. Install the remaining dependencies

Install the packages below separately to avoid replacing the CUDA build of
PyTorch with another build.

```powershell
pip install transformers pandas numpy scikit-learn pillow ftfy matplotlib huggingface_hub
```

## 5. Check CUDA

The first line should print True and the second should name your GPU. If CUDA
is unavailable, fix the Python environment or driver before training.

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## 6. Prepare the dataset

If the dataset is already in CrisisMMD/, skip the download. The historical
launcher uses the existing processed train and validation CSVs and prepares
train and validation when either is missing. The download is about 1.9 GB.

```powershell
hf download QCRI/CrisisMMD --repo-type dataset --local-dir CrisisMMD
```

## 7. Run the seed-42 pilot

```powershell
python -m src.reproduce --recipe v2 --matrix fusion --seeds 42 --tag track2 --workers 6
```

This trains plain fusion and the caption-swap variant. Each run selects a
classification checkpoint using validation macro-F1 and a warning checkpoint
using humanitarian-label disagreement AP. If interrupted, add --resume to
the same command. Keep the checkpoint files locally.

Share summary_val.md and summary_val.csv from the new report/generated/
directory with the team. After reviewing the pilot, run the three-seed matrix
with the same tag and worker count. The launcher reuses completed seed-42
runs when their configuration and artifacts match.

```powershell
python -m src.reproduce --recipe v2 --matrix fusion --seeds 42 43 44 --tag track2 --workers 6
```

## 8. Historical test evaluation

These commands document the historical workflow. Run an official test
evaluation only after team approval and after freezing the comparison using
validation. Follow the final model runbook for the submission model.

```powershell
python -m src.prepare_data --splits test
python -m src.reproduce --recipe v2 --matrix fusion --seeds 42 43 44 --tag track2 --workers 6 --split test
```

Test mode evaluates existing checkpoints and fails when a required checkpoint
is missing.

## 9. Share the results

Share the small result files under runs/disagreement/v2/ and report/generated/.
Keep .pt files on the GPU machine or in team artifact storage. Each config.json
records the checkpoint epochs and SHA-256 hashes.
