"""Fused v5 control modules with state_dict names from the producing commit."""

import json

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, CLIPVisionConfig, CLIPVisionModel

from .config import CLASSES


class TextEncoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        cfg = AutoConfig.from_pretrained(source, local_files_only=True)
        for key in ("dropout", "attention_dropout", "hidden_dropout_prob", "attention_probs_dropout_prob"):
            if hasattr(cfg, key):
                setattr(cfg, key, 0.2)
        self.bert = AutoModel.from_config(cfg)
        self.dim = cfg.hidden_size

    def forward(self, input_ids, attention_mask):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]


class ImageEncoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
        cfg = CLIPVisionConfig.from_dict(raw["vision_config"])
        cfg.dropout = cfg.attention_dropout = 0.1
        self.net = CLIPVisionModel(cfg)
        self.dim = cfg.hidden_size
        self.proj = nn.Dropout(0.2)

    def forward(self, image):
        return self.proj(self.net(pixel_values=image).pooler_output)


def head(outputs):
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(512, outputs))


class LateFusion(nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.text_enc = TextEncoder(directory / "text")
        self.image_enc = ImageEncoder(directory / "image")
        self.text_proj = nn.Sequential(nn.Linear(self.text_enc.dim, 256), nn.GELU(), nn.Dropout(0.2))
        self.image_proj = nn.Sequential(nn.Linear(self.image_enc.dim, 256), nn.GELU(), nn.Dropout(0.2))
        self.missing_text = nn.Parameter(torch.zeros(256))
        self.missing_image = nn.Parameter(torch.zeros(256))
        self.text_head = head(len(CLASSES))
        self.image_head = head(len(CLASSES))
        self.agree_head = head(1)

    def forward(self, batch):
        text = self.text_proj(self.text_enc(batch["input_ids"], batch["attention_mask"]))
        image = self.image_proj(self.image_enc(batch["image"]))
        mt = batch["has_text"].to(text.dtype).unsqueeze(1)
        mi = batch["has_image"].to(image.dtype).unsqueeze(1)
        text = mt * text + (1 - mt) * self.missing_text
        image = mi * image + (1 - mi) * self.missing_image
        fused = torch.cat([text, image], dim=1)
        return {"text": self.text_head(fused), "image": self.image_head(fused),
                "agree": self.agree_head(fused).squeeze(1)}
