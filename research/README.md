# Research reproducibility

## Development reproduction from a clone

Install the release as described in the root README. Set the evidence ZIP and dataset variables to verified local paths. The ZIP is the privately distributed analysis_small.zip or a byte-preserving subset of it. The evaluator validates archive members against the pinned release receipts. Do not reserialize JSON or CSV.

| Mode | Exact ZIP member names, including leading ./ | Additional inputs |
|---|---|---|
| infer | ./routing/data/preflight.json and ./routing/data/val.csv | Dataset root with the images referenced in val.csv and the verified model/local bundle |
| saved | Same two files plus ./routing/runs/control_seed43/validation/manifest.json and ./routing/runs/control_seed43/validation/pred_val_clean.npz | No model weights or dataset needed |

```powershell
$dataset = Read-Host 'Absolute path to local CrisisMMD v2'
$evidence = Read-Host 'Absolute path to verified development evidence ZIP'
python -B research/reproduce_dev.py infer --dataset $dataset --analysis-zip $evidence --bundle model/local
```

The inference mode uses CPU FP32 and the original evaluation transforms, verifies each image SHA-256 and runs the actual checkpoint on development inputs. Recorded metrics were obtained on GPU BF16, so small numerical differences are possible. Use --limit 1 for a development smoke check. The output marks incomplete runs. To recompute the original development metrics directly from the saved logits, without inference:

```powershell
python -B research/reproduce_dev.py saved --analysis-zip $evidence
```

Both modes write JSON to stdout or to a fresh file with --output. An ignored research/local directory can hold private assets or computed files. Neither mode reads the official test split. The separately authorized official evaluation and published aggregates are in the [official evaluator](../evaluation/official_test/) and [results](../docs/results/official_test/official_test_summary.md).

## Producing source and training environment

The producing commit is [d69e9b2e28fed23f9e04a3427648798e85969f1d](https://github.com/Oghuz20/CrisisAlign/tree/d69e9b2e28fed23f9e04a3427648798e85969f1d). The [selected training receipt](../runs/routing/control_seed43/training.public.json) binds its source, initial state, training and development data, final checkpoint, history, configuration and pretrained snapshots. The [public preflight projection](../runs/routing/provenance.public.json) preserves hashes and the resolved recipe, with private paths, row IDs and per-image maps omitted. Its digest field refers to the original preflight, not this projection.

The [training source snapshot](training/src/) contains the original Git blobs needed by src.routing_experiment and its imports. Only its directory location changed. It includes the legacy prepare_data module because routing_data imports the original caption cleaner from it. For this experiment, use routing_data.prepare through the routing runner. It joins only official train/dev IDs to event TSVs, checks row identities, labels, paths and image bytes, retains all 13,608 train and 2,237 dev pairs, and records exact image overlaps. Do not use the legacy prepare_data CLI for this protocol.

For full retraining, use a separate checkout of the producing commit and its [original runbook](https://github.com/Oghuz20/CrisisAlign/blob/d69e9b2e28fed23f9e04a3427648798e85969f1d/V5_IMAGE_HEAD_ROUTING_RUNBOOK.md). The training runner hashes that original checkout, its root requirements and runbook. The source snapshot on this branch supports inspection/import and is not a replacement for the producer's full source receipt. No training was run for this integration.

Use a separate training environment, Python 3.14.6 and CUDA 12.8 with native BF16. Install the producer wheels using the official PyTorch CUDA 12.8 index, then install the remaining versions from requirements-training.txt in the same environment. The recorded GPU was RTX 5070 Ti and cuDNN 91900. The release was separately verified with Python 3.13.5, PyTorch 2.11.0 CPU, torchvision 0.26.0 CPU and Transformers 5.24.0. The old requirements file at the producing revision is not an exact environment receipt; this research lock uses the observed package versions and separately identifies the plotting dependency.

In that original checkout, preflight pins the exact upstream snapshots and verifies dataset bytes:

```powershell
python -B -m src.routing_experiment preflight --dataset $dataset --text-revision b349c1243407b0dcffeabb2337497477286e27ab --image-revision 57c216476eefef5ab752ec549e440a49ae4ae5f3
```

Follow the original runbook's matched seed-42 control and treatment pilot and its gate before launching `python -B -m src.routing_experiment train --arm control --seed 43` and `python -B -m src.routing_experiment validate --arm control --seed 43`. Keep the training and validation population fixed. Checkpoint selection is mean dev text/image macro-F1 with .0001 minimum improvement and patience two. The recipe uses modality dropout .30, no caption swapping, capped inverse-square-root image class weights, AdamW with encoder/vision/head learning rates 2e-5/1e-5/1e-3, weight decay .05, label smoothing .1 and at most five epochs. A rerun can vary numerically across hardware. For the evaluated model, use the released checkpoint and its digest.
