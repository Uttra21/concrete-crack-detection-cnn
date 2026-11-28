"""Shared model definition and inference helpers.

The architecture here must stay identical to the one in the notebook,
otherwise saved checkpoints will not load.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = ["Negative", "Positive"]  # 0 = no crack, 1 = crack

# The training images are 227x227 crops, so large photos are scored
# tile by tile at roughly the same scale the model was trained on.
DEFAULT_TILE = 227


class DefectCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def eval_transform(image_size: int = IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def load_model(checkpoint_path: str | Path, device: str | torch.device = "cpu"):
    """Load a checkpoint saved by the notebook.

    Returns (model, meta) where meta holds image_size and threshold.
    Plain state_dict files (the original .pth format) also load.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        meta = {
            "image_size": int(ckpt.get("image_size", IMAGE_SIZE)),
            "threshold": float(ckpt.get("threshold", 0.5)),
        }
    else:
        state_dict = ckpt
        meta = {"image_size": IMAGE_SIZE, "threshold": 0.5}

    model = DefectCNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, meta


@torch.no_grad()
def predict_proba(model, images: list[Image.Image], image_size: int = IMAGE_SIZE,
                  device: str | torch.device = "cpu", batch_size: int = 64) -> np.ndarray:
    """Return P(crack) for each PIL image."""
    tf = eval_transform(image_size)
    probs = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([tf(im.convert("RGB")) for im in images[i:i + batch_size]])
        out = model(batch.to(device))
        probs.append(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def make_tiles(image: Image.Image, tile: int = DEFAULT_TILE):
    """Split an image into a grid of tiles (edge tiles are shifted inward
    so every tile is full size). Returns (tiles, boxes)."""
    w, h = image.size
    if w <= tile * 1.5 and h <= tile * 1.5:
        return [image], [(0, 0, w, h)]

    def starts(length):
        if length <= tile:
            return [0]
        pos = list(range(0, length - tile + 1, tile))
        if pos[-1] + tile < length:
            pos.append(length - tile)
        return pos

    tiles, boxes = [], []
    for y in starts(h):
        for x in starts(w):
            box = (x, y, min(x + tile, w), min(y + tile, h))
            tiles.append(image.crop(box))
            boxes.append(box)
    return tiles, boxes


def predict_image(model, image: Image.Image, meta: dict | None = None,
                  tile: int = DEFAULT_TILE, device="cpu"):
    """Score a photo of any size.

    Small images are classified whole. Larger ones are tiled and the image
    counts as cracked if any tile is above the threshold.
    Returns a dict with the overall probability, label and per-tile results.
    """
    meta = meta or {"image_size": IMAGE_SIZE, "threshold": 0.5}
    image = image.convert("RGB")
    tiles, boxes = make_tiles(image, tile)
    probs = predict_proba(model, tiles, meta["image_size"], device)
    thr = meta["threshold"]
    max_p = float(probs.max())
    return {
        "crack_probability": max_p,
        "label": CLASSES[int(max_p >= thr)],
        "threshold": thr,
        "tiles": [
            {"box": b, "crack_probability": float(p), "crack": bool(p >= thr)}
            for b, p in zip(boxes, probs)
        ],
    }
