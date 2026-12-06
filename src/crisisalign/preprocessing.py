"""Raw caption normalization and the producing validation image transform."""

import re
from io import BytesIO
from pathlib import Path

import ftfy
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from .config import MANIFEST


def caption(text):
    value = ftfy.fix_text(text)
    value = re.sub(r"https?://\S+", "URL", value)
    value = re.sub(r"@\w+", "@user", value)
    value = re.sub(r"^\s*RT\s+@user:?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", value.replace("#", "")).strip()
    return bertweet_placeholders(value)


def bertweet_placeholders(value):
    value = re.sub(r"\bURL\b", "HTTPURL", value)
    return re.sub(r"@user\b", "@USER", value)


class Preprocessor:
    def __init__(self, directory):
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "text", local_files_only=True)
        spec = MANIFEST["preprocessing"]
        self.transform = transforms.Compose([
            transforms.Resize(spec["validation_resize_short_edge"]),
            transforms.CenterCrop(spec["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(spec["image_mean"], spec["image_std"]),
        ])

    def __call__(self, text, image, *, prepared=False):
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be a string or None")
        if image is not None and not isinstance(image, (bytes, str, Path, Image.Image)):
            raise TypeError("image must be image bytes, a local path, a PIL image, or None")
        clean = (bertweet_placeholders(text) if prepared else caption(text)) if text is not None else ""
        # Whitespace-only raw captions are missing; an explicit nonempty caption can
        # normalize to an empty string, as in the original dataset.
        has_text = text is not None and (prepared or bool(text.strip()))
        has_image = image is not None
        if not (has_text or has_image):
            raise ValueError("Provide at least one modality")
        if not has_image:
            pixels = torch.zeros(3, 224, 224)
        elif isinstance(image, Image.Image):
            pixels = self.transform(image.convert("RGB"))
        else:
            with Image.open(BytesIO(image) if isinstance(image, bytes) else Path(image)) as im:
                pixels = self.transform(im.convert("RGB"))
        result = dict(self.tokenizer([clean], padding=True, truncation=True,
                                     max_length=64, return_tensors="pt"))
        return {"input_ids": result["input_ids"], "attention_mask": result["attention_mask"],
                "image": pixels.unsqueeze(0), "has_text": torch.tensor([float(has_text)]),
                "has_image": torch.tensor([float(has_image)])}
