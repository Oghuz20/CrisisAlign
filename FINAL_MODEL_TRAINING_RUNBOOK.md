# Final CrisisAlign model training runbook

Use this guide after the reviewed implementation commit is on `fix/overfitting-analysis`. Run commands from that checkout in PowerShell. CrisisAlign trains DistilBERT and MobileNetV3-Large together in each multimodal run. Their features feed a shared late-fusion model with text, image and agreement heads.

Run two CUDA jobs, both at seed 42. The first is the v3 unweighted control. The second uses the same architecture and settings with capped-sqrt weighting on the image classification loss. This pair measures whether weighting helps rare-class recognition and how it affects disagreement ranking and calibration. The release evaluator selects the checkpoint using validation. Official test evaluation is a separate, later step.

## 1. Update the GPU checkout

```powershell
git status --short
git switch fix/overfitting-analysis
git pull --ff-only origin fix/overfitting-analysis
git rev-parse HEAD
git status --short
```

Use the reviewed commit and a clean src/ tree. Preserve any existing local artifacts and any in-progress work before pulling. These commands apply to the feature branch checkout.

## 2. Verify the environment

Prefer the environment that produced the published RTX 5070 Ti, CUDA 12.8 and BF16 pilots. Activate it first if available. For a fresh Windows environment with Python 3.14.6 and a CUDA 12.8-compatible driver, the pilot package baseline is:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
$packages = Get-Content requirements.txt | Where-Object { $_ -match '^[a-zA-Z]' -and $_ -notmatch '^torch(vision)?==' }
python -m pip install @packages
python -m pip check
nvidia-smi
python -B -c "import torch; from src.precision import autocast_dtype; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), autocast_dtype(torch.device('cuda'))); print(torch.ones(1, device='cuda').item())"
python -B -m src.final_model --help
python -B -m src.final_model plan
```

Keep the same source, Python packages, device and precision for both arms. Native BF16 is preferred. The existing pipeline uses scaled FP16 when native BF16 is unavailable. The prior v2 reference is eligible only when its evaluation device and precision match. The first training may need the pinned DistilBERT files and torchvision ImageNet-V2 weights from the usual upstream caches. Keep the pinned tokenizer/config files cached for export.

## 3. Prepare only train and dev

Use the team's CrisisMMD v2.0 copy under CrisisMMD/. Its humanitarian/train.json and humanitarian/dev.json must be present along with the event TSVs and images. Use the same release and layout as the historical branch runs if available.

```powershell
python -B -m src.final_model data
```

This prepares train and dev if both CSVs are absent, then checks the split markers, mapped label consistency, unique pairs, exact official pair membership, separate tweet IDs and expected counts of 13,608 train and 2,237 validation pairs. It prints their SHA-256 records. If only one CSV is present or validation fails, inspect and preserve those files before restoring the known data. Keep all images and CSVs fixed throughout both runs. The byte hashes must match the earlier run for its fallback to be eligible. The command uses the official branch membership and annotation/readability filters, with no cross-split image filtering.
Confirm that `data` succeeds before starting training. The preceding `plan` command prints both run directories, the fixed configuration and the selection policy.

## 4. Train and evaluate the fixed matrix

```powershell
python -B -m src.final_model train --arm control
if ($LASTEXITCODE -ne 0) { throw 'Control training blocked' }
python -B -m src.final_model validate --arm control
if ($LASTEXITCODE -ne 0) { throw 'Control validation blocked' }
python -B -m src.final_model train --arm weighted
if ($LASTEXITCODE -ne 0) { throw 'Weighted training blocked' }
python -B -m src.final_model validate --arm weighted
if ($LASTEXITCODE -ne 0) { throw 'Weighted validation blocked' }
```

Both arms use DistilBERT and MobileNetV3-Large, plain 256-dimensional late fusion, and text CE + image CE + 0.5 agreement BCE. The v3 encoder, attention and projection dropout are .2. Head dropout is .3, label smoothing .1, weight decay .05, AdamW learning rates 2e-5/1e-4/1e-3 for text/image/heads, 6% linear warmup, batch size 32, six workers, five epochs and patience two per objective. Modality dropout and caption swap are both zero in training. The weighted arm uses training-only clipped inverse-square-root frequencies on image CE. Each arm saves the classification macro-F1 checkpoint, the learned-AP warning checkpoint, and last.pt. Validation saves the five conditions for each checkpoint. The experiment tag is fixed and config fingerprints distinguish the arms.

There are no scheduled seeds 43 or 44 in this final matrix. Historic multi-seed results remain the robustness evidence.

The classification checkpoint is the epoch with the best validation mean macro-F1 across the text and image heads under the existing selection rule. The warning checkpoint is selected by learned-head average precision (AP) on clean validation. The two can come from different epochs. Each `validate` command evaluates both saved checkpoints for its arm and writes their prediction archives and manifests.

## 5. Score validation and select the release checkpoint

If the team has the v2 unweighted control's original classification checkpoint and predictions, restore its five matching root NPZs from seed42_npz.zip into its existing run layout. Preserve the originals and published manifests. The fallback requires the original checkpoint, compatible data and precision, the same row IDs and targets, and verified hashes. The legacy tokenizer revision may be unrecorded; the package records that and exports the same pinned canonical tokenizer used for the final v3 arms. Missing files make the fallback unavailable. A ZIP by itself cannot supply trained weights.

```powershell
$plan = python -B -m src.final_model plan | ConvertFrom-Json
$plan.arms.control.run
$plan.arms.weighted.run
python -B -m src.final_model select
if ($LASTEXITCODE -ne 0) { throw 'Final selection blocked' }
$release = 'report/final_model/final-track2-dec2026'
$selection = Get-Content -Raw "$release/selection.json" | ConvertFrom-Json
$checkpoint = Join-Path $selection.selected.run_dir $selection.selected.checkpoint.file
if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash -ne $selection.selected.checkpoint.sha256) {
    throw 'Selected checkpoint hash mismatch'
}
Get-Content "$release/selection.md"
```

Selection invokes the offline scorer, checks metadata, ID alignment and prediction hashes, and generates the comparison tables and figures under validation/. If you need to audit the two new runs independently, use a fresh tag:

```powershell
python -B -m src.rescore --run-dir $plan.arms.control.run --run-dir $plan.arms.weighted.run --tag final-track2-validation-audit
```

The selector considers classification checkpoints only. Starting from the compatible v2 checkpoint when available, each challenger must gain .005 clean label-derived AP, preserve critical hits and F1 and the number of disagreements caught at 60% workload, and satisfy the precision, macro-F1 and calibration guardrails in the frozen plan. Weighted must also clear the matched control. Ties and gains below the margin keep the incumbent. AUROC and the 50%/70% budgets are reported as supporting evidence. Keep both selected-by-objective state dictionaries and last.pt for both arms in backed-up artifact storage. Keep the exact selected state dictionary separately with its recorded SHA-256.

## 6. Package the model for the demonstration

```powershell
python -B -m src.final_model package
if ($LASTEXITCODE -ne 0) { throw 'Package blocked' }
python -B -c "from src.model_package import load_package; model, tokenizer, meta = load_package('model_packages/final-track2-dec2026', 'cpu'); print(meta['classes'], model.training)"
```

Keep model_packages/final-track2-dec2026/ together. It contains model.pt, the packaged text config/tokenizer, package.json with per-file hashes and preprocessing, and the selection manifest and report. The future container should mount this directory read-only and use the reviewed repository code with PyTorch and torchvision wheels for its platform plus the pinned Transformers and preprocessing dependencies. Use load_package(package_dir, 'cpu') or load_package(package_dir, 'cuda') in the future FastAPI lifespan handler. The loader reads local assets and restores the state dictionary strictly, with no pretrained download.

Preserve the entire package, including the `text/` directory with its configuration, tokenizer and supporting files. The CPU check above verifies the recorded hashes and loads the selected weights with the local tokenizer. It should print the five classes and `False` for training mode.

For each request, clean the caption using src.prepare_data.clean_text and tokenize with max length 64 and truncation. Convert the image to RGB and run src.data.image_transform(False). Use a zero image tensor or empty caption and set the corresponding has_image / has_text flag when absent. Require at least one modality. Call the model under inference mode, convert logits to float32 NumPy, and call src.metrics.disagreement_scores with the availability flags. Return class argmax labels and the hybrid score with the strict > .5 warning decision. The score describes ranked humanitarian annotation disagreement. No HTTP application or Docker image is needed to verify the model contract.

## 7. Run the official test only after validation selection is frozen

After the team freezes selection.json and the packaged checkpoint, run:

```powershell
python -B -m src.final_model test --confirm-frozen
```

The command verifies the package and frozen sources before accessing test files. It prepares test only if the processed table is absent, verifies test tweet disjointness and evaluates the single selected checkpoint. Hybrid routing, the threshold and review budgets are already frozen. Use the new test/summary.md and test/scores.csv for the paper. Raw test predictions stay under the ignored model_packages/ path. Keep the selection unchanged after this step.

## 8. Recovery and publication

- An interrupted training with last.pt can resume using python -B -m src.final_model train --arm control --resume or the same command with --arm weighted. Keep the source, configuration and data identical. A completed or damaged manifest blocks retraining into that path.
- If validation stops, run the same validate command again. It checks completed artifacts and resumes missing or incomplete evaluation for that final run. Preserve and investigate any identity or hash mismatch. Use the same CUDA environment.
- If CUDA is unavailable, run the environment checks above in the active virtual environment and verify the driver and CUDA-enabled PyTorch build. If you see `no kernel image is available`, verify that the installed wheel supports your GPU. For an out-of-memory error, close other GPU workloads and check free memory with `nvidia-smi`. Keep the frozen batch size and precision policy, and report any failure that persists.
- A final test attempt uses its own locked directory. Preserve partial outputs if it fails. Diagnose the failure before any explicitly authorized retry of the same frozen model. A successful report blocks subsequent attempts.
- For publication, retain the NPZs and .pt files in approved artifact storage alongside the manifests. Commit only small reports, configurations and provenance. Keep CrisisMMD/, data/, model_packages/, environment folders, raw predictions and all checkpoint files out of Git.

After training and the deferred authorized test, review and publish only the named result files:

```powershell
$plan = python -B -m src.final_model plan | ConvertFrom-Json
foreach ($run in @($plan.arms.control.run, $plan.arms.weighted.run)) {
    git add -- "$run/config.json" "$run/started.json" "$run/history.csv" "$run/learning_curve.png" "$run/eval_val.json" "$run/evaluation_val.json" "$run/warning/eval_val.json" "$run/warning/evaluation_val.json"
    if ($LASTEXITCODE -ne 0) { throw "Could not stage provenance for $run" }
}
git add -- report/final_model/final-track2-dec2026
git diff --cached --check
git diff --cached --stat
git status --short
git commit -m "Publish frozen CrisisAlign final model results"
git push origin fix/overfitting-analysis
```

Review the staged file list before committing and keep the package and raw inputs outside Git.

Send the team the Git commit hash, the selection report and manifest paths, the selected checkpoint filename and SHA-256, and the artifact-storage location of the verified package, both runs' checkpoints and validation predictions. Include the test summary after the authorized test, or state that the test is still pending. Report any interruptions or environment problems.

## Success checklist

- [ ] Two matched CUDA runs completed once at seed 42 and retained both objective checkpoints.
- [ ] Each objective has all five verified validation prediction archives.
- [ ] selection.json names exactly one classification checkpoint and its SHA-256.
- [ ] CPU package loading succeeds with local assets.
- [ ] Official test was run only after the team froze selection and package.
- [ ] Figures, tables and provenance are published, and the exact weights and archives are backed up privately.
