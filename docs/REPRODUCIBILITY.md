# Reproducibility

The producing source is `d69e9b2e28fed23f9e04a3427648798e85969f1d` on `experiment/v5-image-head-routing`. This release builds the fused evaluation architecture from local configs and loads every tensor using weights-only, strict CPU staging. The selected file has 410 float32 tensors. The release implements only the selected inference path. The training recipe, checkpoint digest, original class order, data fingerprint and dependency versions are in the [manifest](../src/crisisalign/manifest.json).

For numerical parity on a known development row, supply the original routing analysis ZIP and the local CrisisMMD dataset directory. The command checks the dev IDs, prediction archive, checkpoint and image hash before comparing logits and probabilities. CPU FP32 and the producing GPU BF16 can differ. The provisional per-value limits (.15 logits and .04 probabilities) are diagnostics rather than established parity bounds. Display the measured deltas whenever reporting parity.

```powershell
python examples/check_dev_parity.py --bundle model/local --analysis-zip ../analysis_small.zip --dataset D:/AiAcademy/CrisisAlign/CrisisMMD --index 0
```

The example uses only an identified clean development row. It does not run a corpus evaluation. Standard smoke-test instructions are in the [integration guide](INTEGRATION_GUIDE.md).
