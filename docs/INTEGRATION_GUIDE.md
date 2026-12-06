# Python service integration

## 1. Obtain the source and bundle

After publication, clone the repository and select the release tag.

```powershell
git clone https://github.com/Oghuz20/CrisisAlign.git
Set-Location CrisisAlign
git switch --detach v1.0.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
python -m pip install .
New-Item -ItemType Directory -Force model/local
gh release download v1.0.0 --repo Oghuz20/CrisisAlign --pattern crisisalign-v5-seed43.pt --dir model/local
(Get-FileHash model/local/crisisalign-v5-seed43.pt -Algorithm SHA256).Hash.ToLowerInvariant()
python -m crisisalign.fetch_assets model/local
```

The expected weight SHA-256 is `421a117a0ba2c0c49b7e339b0284a7c3f9c37c2f08593873cebab70e3a2322fc`. If the release is pending, use the verified file extracted from `./routing_control/seed43/best.pt` in the team's checkpoint archive under the filename above. Asset acquisition fetches only five small files at the pinned revisions. For an offline machine, copy the verified `model/local` folder from a machine with access. The loader checks every file against the bundled manifest. See the [bundle layout](../model/README.md).

For CUDA, install a matching supported CUDA build of PyTorch and torchvision first, for example using the official PyTorch CUDA 12.8 wheel index. Then install this package and choose `device="cuda"` explicitly. Each service process holds its own model. The checkpoint alone is about 885 MB and FP32 model tensors require comparable resident memory, with additional memory for initialization, the runtime and activations. End-to-end RAM and latency have not been benchmarked.

## 2. Load once at application startup

Use a service lifespan hook or equivalent initialization. Forward uploaded bytes, never accept a client-provided server path. Use your web framework's thread pool for synchronous model execution if the request handler is asynchronous.

```python
from crisisalign.inference import CrisisAlign

predictor = CrisisAlign("model/local", device="cpu")

def predict_for_request(caption: str | None, uploaded_image: bytes | None) -> dict:
    return predictor.predict(caption, uploaded_image)
```

Text accepts a Unicode string or `None`. Image accepts bytes, a PIL image, a local path for trusted Python callers, or `None`. The transform uses RGB, the original validation resizing and CLIP normalization. Pass one modality or both. Whitespace-only text is treated as missing. An empty request raises `ValueError`; bad input types raise `TypeError`; invalid image data raises a Pillow decode error. Apply file-size and image-dimension limits at the service boundary. A startup hash, device or strict-loading error should fail startup.

A partial response schema with illustrative values follows. Each probability dictionary contains all five categories in the manifest.

```json
{
  "text_label": "other_relevant_information",
  "image_label": "infrastructure_and_utility_damage",
  "text_available": true,
  "image_available": false,
  "text_prediction_basis": "text_available",
  "image_prediction_basis": "text_assisted_estimate",
  "agreement_probability": 0.35,
  "learned_disagreement_score": 0.65,
  "label_derived_disagreement_score": null,
  "disagreement_score": 0.65,
  "score_method": "learned"
}
```

With both inputs, the warning uses one minus the dot product of the class probabilities. With either input missing, it uses one minus the learned agreement sigmoid and marks the absent class output as an estimate from the available modality. Agreement refers to humanitarian categories. Treat the warning as a review ranking score.

## 3. Verify exact-checkpoint inference

Set a path to a real locally available photo before running the tests.

```powershell
$env:CRISISALIGN_BUNDLE = (Resolve-Path model/local).Path
$env:CRISISALIGN_SMOKE_IMAGE = (Resolve-Path 'path-to-local-photo.jpg').Path
python -m unittest discover -s tests -v
python examples/predict_example.py --bundle model/local --text 'Flood damage reported' --image $env:CRISISALIGN_SMOKE_IMAGE
```

Require the CPU/offline and missing-input integration cases to pass. The CUDA comparison runs on CUDA-enabled systems and uses an absolute FP32 probability tolerance of .003. A separate optional development-parity command and its provisional BF16 tolerances are in [reproducibility notes](REPRODUCIBILITY.md).

For an offline service, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before startup and point the loader at the populated bundle. The CPU smoke test also blocks socket connections while loading the model and making predictions.
