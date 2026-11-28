"""Convert models/crack_cnn.pth into the files the browser app needs.

    pip install onnx onnxscript onnxruntime
    python deploy/export_onnx.py

Writes docs/model.onnx and docs/model.json (threshold, image size, tile size),
then checks that ONNX Runtime gives the same outputs as PyTorch.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model import DEFAULT_TILE, MEAN, STD, load_model  # noqa: E402

CKPT = ROOT / "models" / "crack_cnn.pth"
OUT_DIR = ROOT / "docs"


def main():
    if not CKPT.exists():
        sys.exit(f"{CKPT} not found. Run the notebook first.")
    OUT_DIR.mkdir(exist_ok=True)

    model, meta = load_model(CKPT, "cpu")
    size = meta["image_size"]
    dummy = torch.randn(2, 3, size, size)

    onnx_path = OUT_DIR / "model.onnx"
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    (OUT_DIR / "model.json").write_text(json.dumps({
        "image_size": size,
        "threshold": round(meta["threshold"], 4),
        "tile": DEFAULT_TILE,
        "mean": MEAN,
        "std": STD,
        "classes": ["Negative", "Positive"],
    }, indent=2))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    x = torch.randn(5, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB) and model.json")
    print(f"Max difference PyTorch vs ONNX: {diff:.2e}")
    if diff > 1e-3:
        sys.exit("Outputs differ too much; do not deploy this export.")


if __name__ == "__main__":
    main()
