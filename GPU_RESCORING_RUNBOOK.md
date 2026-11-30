# GPU teammate handoff for Strategy C

Run commands from the **experimental branch checkout** in PowerShell. Use the existing Python environment with NumPy, scikit-learn and Matplotlib. The scorer reads validation artifacts and needs no dataset, checkpoint weights, GPU, training or model inference. It calculates learned, label-derived, hybrid and hard-argmax scores with fixed 50%, 60% and 70% review budgets.

## Reproduce the current CPU report

```powershell
$cpu = 'runs/disagreement/v2/multimodal_seed42-34631196455259ac'
$swap = 'runs/disagreement/v2/multimodal_swap0.25_seed42-b62a47defaba44da'
$control = 'runs/disagreement/v2/multimodal_seed42-97ef3b3f118e5d40'
$weighted = 'runs/disagreement/v2/multimodal_seed42-d23e0beabd47f133'
$overlap = 'report/diagnostics/rare-image-42/analysis.json'
python -B -m src.rescore --run-dir $cpu --run-dir $swap --gpu-summary-run $control --gpu-summary-run $weighted --overlap-report $overlap --historical-pair --tag strategy-c-cpu-reproduction
```

Output goes under report/validation_rescore/. Choose an unused tag for each generation. Use --checkpoint classification or --checkpoint warning to audit one objective; the default is all. The summary flags GPU rows as published learned-head evidence.

## Recover the existing GPU exports

- For **each** of the control and weighted run directories above, recover these five files from both the run root and its warning/ subdirectory, for **20 archives total**.
  - pred_val_clean.npz
  - pred_val_text_missing.npz
  - pred_val_image_missing.npz
  - pred_val_text_swapped.npz
  - pred_val_image_swapped.npz
- Keep the original evaluation_val.json and eval_val.json alongside the archives. Each root manifest refers to the classification checkpoint, and each warning/ manifest refers to the learned-AP checkpoint.
- Preserve best_classification_epoch4.pt, best_warning_epoch2.pt, and last.pt locally in each run root. Compare the two selected checkpoint file hashes to config.json if you inventory them. The offline scorer validates their recorded identity without loading their contents.
- Keep recovered artifacts together. If an original NPZ is absent or its hash differs, retain available files and report the discrepancy. A new frozen-checkpoint validation export would need separate approval and provenance. The checked-in summary supports the existing weighting comparison in the meantime.

## Check hashes and create the GPU report

```powershell
foreach ($run in @($control, $weighted)) {
    foreach ($directory in @($run, (Join-Path $run 'warning'))) {
        $manifest = Get-Content -Raw (Join-Path $directory 'evaluation_val.json') | ConvertFrom-Json
        foreach ($prediction in $manifest.predictions.PSObject.Properties) {
            $file = Join-Path $directory ("pred_val_" + $prediction.Name + ".npz")
            $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
            if ($actual -ne $prediction.Value) { throw "Prediction hash mismatch for $file" }
        }
    }
}
python -B -m src.rescore --run-dir $control --run-dir $weighted --overlap-report $overlap --tag strategy-c-gpu-seed42
```

The scorer checks each archive hash and the evaluation/checkpoint records, then validates class order, required arrays, unique pair IDs and aligned targets for each condition. The legacy archives obtain class order from the producing config fingerprint and availability from the recorded stress condition. New exports can explicitly store per-row flags and class order.

For the feature branch, share the derived summary, scores, review-budget CSV, figures and report manifest under report/validation_rescore/strategy-c-gpu-seed42/. Keep raw datasets, processed split CSVs, training checkpoints, downloaded weights and environment folders out of Git. Share the hash-matched prediction archives via the team's approved artifact storage. Include their hashes and the exact run paths so the report can be regenerated.

## Qısa təhvil mesajı

Seed 42 üçün CUDA/BF16 control və capped-sqrt run-larının hər ikisində classification və warning checkpoint-lərinin mövcud validation NPZ fayllarını tapmaq lazımdır. Cəmi 20 faylın SHA-256 dəyərlərini evaluation_val.json ilə yoxla, sonra src.rescore ilə validation hesabatını yarat. Yeni təlim tələb olunmur. Checkpoint-ləri və dataset-i lokal saxla, hesabatı və manifesti komanda ilə paylaş. Fayl çatışmırsa və ya hash uyğun gəlmirsə, hansı fayl olduğunu qeyd et.
