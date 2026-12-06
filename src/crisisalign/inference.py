from pathlib import Path

import torch

from .config import verify_bundle
from .model import LateFusion
from .preprocessing import Preprocessor
from .scoring import response


class CrisisAlign:
    """Load a verified local bundle once and make evaluation-mode predictions."""

    def __init__(self, directory, device="cpu"):
        directory = Path(directory)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        verify_bundle(directory)
        self.preprocess = Preprocessor(directory)
        self.model = LateFusion(directory)
        state = torch.load(directory / "crisisalign-v5-seed43.pt", map_location="cpu",
                           weights_only=True, mmap=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, text=None, image=None):
        batch = self.preprocess(text, image)
        out = self.model({key: tensor.to(self.device) for key, tensor in batch.items()})
        return response(out["text"][0].softmax(0).tolist(), out["image"][0].softmax(0).tolist(),
                        out["agree"].sigmoid().item(), bool(batch["has_text"].item()),
                        bool(batch["has_image"].item()))
