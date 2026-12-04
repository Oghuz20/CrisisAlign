# V5 image-head routing experiment

Use this guide for the controlled routing experiment. Historical v5 runs are descriptive context. The newly trained control is the matched comparison.

## Hypothesis and fixed recipe

When a disaster caption and picture describe different humanitarian categories, caption features may pull the image prediction toward the caption. Both arms train BERTweet-base, CLIP ViT-B/16 and the same three heads together. The control uses the original fused image route. The treatment zeros the caption half of the image head's input whenever the image is effectively available, including after synthetic modality dropout. When the image is absent or masked, the treatment uses the existing caption-assisted route. Text and agreement heads always receive the original shared input. The route uses availability flags and never uses the true category labels.

Both arms use modality dropout .30, no caption swap, AdamW rates 2e-5 / 1e-5 / 1e-3 for text / image / heads, weight decay .05, label smoothing .1, batch size 32, six workers, 6% linear warmup, gradient clipping 1, up to five epochs and patience two. The formula sqrt(mean class count / class count) is rounded to four decimals and clipped to [.75, 1.5]. It is recomputed from the prepared train rows. The agreement BCE coefficient is .5. Selection is mean text/image validation macro-F1 with .0001 minimum improvement. The experiment runs only on native CUDA BF16.

## Get the code and verify the environment

From your existing checkout, run:

```powershell
git status --short
git fetch origin
git switch experiment/v5-image-head-routing
git pull --ff-only origin experiment/v5-image-head-routing
git log -1 --oneline
```

If the local branch does not exist, use git switch --track origin/experiment/v5-image-head-routing for the switch step. Keep the historical checkouts separate.

Use Python 3.12–3.14 with a compatible CUDA-enabled PyTorch and torchvision pair and a GPU with native BF16. The existing fixed batch size of 32 may need a card in the 16 GB class or larger. Close competing workloads. Install the wheel pair recommended by the [PyTorch installer](https://pytorch.org/get-started/locally/) for your driver and GPU. Then install the remaining repository requirements without replacing the CUDA wheels:

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
python --version
nvidia-smi
$packages = Get-Content requirements.txt | Where-Object { $_ -match '^[a-zA-Z]' -and $_ -notmatch '^torch(vision)?==' } | ForEach-Object { ($_ -split '#', 2)[0].Trim() }
python -m pip install @packages
python -m pip check
python -B -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported(including_emulation=False))"
python -B -m src.routing_experiment --help
```

In PowerShell versions that do not support PSNativeCommandUseErrorActionPreference, check $LASTEXITCODE after each command below and stop at the first failure.

## Prepare and freeze data and pretrained inputs

Use the existing CrisisMMD v2.0 folder containing humanitarian/train.json, humanitarian/dev.json, files_individual_events/*.tsv and the referenced images. If needed, obtain the project's official dataset release using the README dataset command. The experiment needs no historical processed files or trained v5 checkpoints. For a dataset in a different folder, replace the value of $dataset with that local path.

```powershell
$dataset = (Resolve-Path .\CrisisMMD).Path
python -B -m src.routing_experiment preflight --dataset $dataset
if ($LASTEXITCODE -ne 0) { throw 'Routing preflight failed' }
```

Preflight builds a new private folder data/v5_image_head_routing/. It preserves the original split order and all 13,608 train and 2,237 dev pairs. It checks for repeated pair IDs and split-crossing tweet/image IDs, verifies images, and checks 1,223 disagreement targets and 87 critical image positives on dev. It records existing exact train/dev image content overlap without deleting rows. It uses the shared event TSVs as the annotation source, selecting only official train/dev IDs. It never opens the official test split JSON or uses test images or labels. Historical near-duplicate filtering is outside this experiment.

Preflight resolves both upstream models to immutable revision SHAs once, downloads the selected weight file plus config/tokenizer assets if uncached, hashes the snapshots, and checks they load. Both arms use those exact local snapshots. Optional --text-revision and --image-revision override the initial lookup if the team already has named revisions. The receipt hashes official split files, shared annotation inputs, each referenced train/dev image, prepared tables, class order, preprocessing, recipe and source. It records actual package versions, GPU and CUDA. Do not refresh the receipt or change GPU, source, dependencies, images, or tokenizer between arms. Execution rechecks the receipt and input hashes before training or evaluation. Same-seed comparisons also require an identical initial model-state hash.

## Run the seed-42 pilot

Run in order. Training and validation are sequential. Evaluation restores best.pt from classification selection and exports clean, text missing, image missing, text swapped and image swapped dev conditions. The reporting command compares matched row IDs, labels, swap donors, manifests and checkpoint hashes.

```powershell
python -B -m src.routing_experiment train --arm control --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Seed-42 control training failed' }
python -B -m src.routing_experiment validate --arm control --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Seed-42 control validation failed' }
python -B -m src.routing_experiment train --arm treatment --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Seed-42 treatment training failed' }
python -B -m src.routing_experiment validate --arm treatment --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Seed-42 treatment validation failed' }
python -B -m src.routing_experiment compare
if ($LASTEXITCODE -ne 0) { throw 'Seed-42 comparison failed' }
```

Read report/v5_image_head_routing/pilot42.md and pilot42.json. The pilot may continue only if both conflict-subset and overall image macro-F1 deltas are strictly positive. Major pilot safeguard violations are AP or AUROC loss greater than .006, text macro-F1 loss greater than .010, or image ECE increase greater than .020. If any of these conditions fail, stop and keep the existing v5 baseline. A passing pilot permits replication and makes no claim of final success.

Historical v5 modality-dropout runs recorded about six minutes per arm, so budget roughly 12 minutes of training for the pilot and 36 minutes for all six runs at comparable throughput. Preflight, downloads, integrity checks and evaluation are additional.

## Follow-up only after a passing pilot

```powershell
foreach ($seed in @(43, 44)) {
    python -B -m src.routing_experiment train --arm control --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Control training failed for $seed" }
    python -B -m src.routing_experiment validate --arm control --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Control validation failed for $seed" }
    python -B -m src.routing_experiment train --arm treatment --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Treatment training failed for $seed" }
    python -B -m src.routing_experiment validate --arm treatment --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Treatment validation failed for $seed" }
}
python -B -m src.routing_experiment compare --all-seeds
```

The CLI recomputes the pilot gate before allowing either follow-up seed. End the experiment after these fixed seeds. Do not adjust the recipe after seeing the pilot.

## Frozen success criteria

All differences are treatment minus control. Use the mean of the three paired seeds. Primary requirements are a gain of at least .010 conflict-subset image macro-F1 and .005 overall image macro-F1, with both gains positive in at least two seeds.

In addition, require either:

- Critical-image F1 gain of at least .020, at least three additional true critical image hits out of 87 on average, and precision loss at most .020.
- At least eight additional disagreement positives found at the same 60% review workload, with no decrease in critical-image F1.

Safeguards are label-derived AP loss at most .003, label-derived AUROC loss at most .003, text macro-F1 loss at most .005, and image top-label ECE increase at most .010. Reports include warning precision, recall, F1 and alert rate at strict score > .5. Fixed review budgets are floor(50%, 60%, 70% of dev size), with ties ordered by tweet ID then image ID. Missing-input hybrid scoring uses the learned head. The other conditions use the category-probability disagreement score. Report stress results alongside the decision. A treatment that misses any required criterion remains an ablation.

## Preserve and publish artifacts

Keep data/v5_image_head_routing/preflight.json and its CSVs in private team storage. Keep the pinned pretrained cache or an exact copy of the recorded snapshots. In each ignored runs/v5_image_head_routing/{arm}_seed{seed}/ folder, keep started.json, training.json, history.csv, learning_curve.png, best.pt, and validation/ with all five pred_val_*.npz and manifest.json. The two JSON files in the run root record the resolved config, environment, weight digests, dataset fingerprint and checkpoint identity.

For portable use later, preserve best.pt, training.json and the pinned text tokenizer/config and vision config together. Recreate the architecture using src.models.build_model with .30 modality dropout and the recorded image_head_routing, then load the state dict with torch.load(..., weights_only=True) and use the recorded preprocessing. The validation command already reconstructs the exact model from the pinned local snapshots and verifies best.pt before loading. The current experiment does not select a new production release.

Publish only the small report files after verifying them. If the pilot passes, finish the follow-up seeds before committing results so that the producing source commit stays the same. If the pilot stops the experiment, publish just the pilot reports.

```powershell
git branch --show-current
git status --short
git add -- report/v5_image_head_routing/pilot42.json report/v5_image_head_routing/pilot42.md
# Add the following only after a completed three-seed comparison:
# git add -- report/v5_image_head_routing/seeds42-44.json report/v5_image_head_routing/seeds42-44.md
git diff --cached --stat
git diff --cached --check
git commit -m "Publish v5 image-head routing validation results"
git push origin experiment/v5-image-head-routing
```

Keep datasets, prepared CSVs, weights, NPZ predictions, pretrained caches and credentials outside Git. Send the team the report commit, pilot or final decision, and private artifact-storage location.

## Troubleshooting and test restriction

- A missing image, wrong row count, unknown label, or changed hash stops preflight or execution. Restore the expected dataset and check its layout. Preserve the receipt and partial runs. Do not patch a single arm's data.
- A missing snapshot or failed encoder load stops preflight. Restore the recorded local cache or complete the first preflight with access to both upstream repositories.
- A CUDA out-of-memory error requires freeing competing GPU workloads or moving both arms to a compatible machine with more memory. Keep batch size, precision and all other training settings fixed.
- An interrupted training directory has no valid training.json completion receipt. This workflow has no mid-run resume. Preserve the incomplete folder outside the active run path, then restart that arm from its pinned initialization on the same frozen preflight. An interrupted validation can be rerun after the incomplete attempt has exited. Its final validation/ directory appears only when all predictions and its manifest are ready.
- This CLI exposes validation only. Do not invoke the historical test or ensemble launcher for this experiment. A future official test requires a separately frozen candidate and explicit team authorization.
