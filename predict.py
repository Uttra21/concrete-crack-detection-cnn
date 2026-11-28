"""Classify concrete images from the command line.

Usage:
    python predict.py path/to/image.jpg
    python predict.py path/to/folder --model models/crack_cnn.pth --json
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from src.model import DEFAULT_TILE, load_model, predict_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="Concrete crack detection")
    parser.add_argument("input", help="Image file or folder of images")
    parser.add_argument("--model", default="models/crack_cnn.pth")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the threshold stored in the checkpoint")
    parser.add_argument("--tile", type=int, default=DEFAULT_TILE,
                        help="Tile size in pixels for large photos")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_model(args.model, device)
    if args.threshold is not None:
        meta["threshold"] = args.threshold

    path = Path(args.input)
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS) \
        if path.is_dir() else [path]

    results = []
    for f in files:
        r = predict_image(model, Image.open(f), meta, args.tile, device)
        r["file"] = str(f)
        results.append(r)
        if not args.json:
            n_crack = sum(t["crack"] for t in r["tiles"])
            tiles = f"  ({n_crack}/{len(r['tiles'])} tiles cracked)" if len(r["tiles"]) > 1 else ""
            print(f"{f.name}: {r['label']}  p(crack)={r['crack_probability']:.3f}{tiles}")

    if args.json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
