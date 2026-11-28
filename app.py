"""Gradio web app for concrete crack detection.

Run locally:   python app.py
Deploy:        push this repo (with models/crack_cnn.pth) to a Hugging Face Space
               with the Gradio SDK. See README "Deployment".
"""

import os
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw

from src.model import DEFAULT_TILE, load_model, predict_image

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/crack_cnn.pth"))

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Train the model with the notebook first; "
        "it saves models/crack_cnn.pth."
    )

MODEL, META = load_model(MODEL_PATH, "cpu")
EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.jpg")) if Path("examples").exists() else []


def draw_overlay(image: Image.Image, tiles: list[dict]) -> Image.Image:
    """Shade cracked tiles red and outline every tile."""
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for t in tiles:
        if t["crack"]:
            alpha = int(60 + 120 * t["crack_probability"])
            draw.rectangle(t["box"], fill=(220, 30, 30, alpha), outline=(220, 30, 30, 255), width=3)
        elif len(tiles) > 1:
            draw.rectangle(t["box"], outline=(255, 255, 255, 90), width=1)
    return Image.alpha_composite(base, layer).convert("RGB")


def analyse(image, threshold, tile_size):
    if image is None:
        return None, {}, "Upload an image."
    meta = {**META, "threshold": threshold}
    r = predict_image(MODEL, image, meta, int(tile_size))
    p = r["crack_probability"]
    n = len(r["tiles"])
    n_crack = sum(t["crack"] for t in r["tiles"])

    verdict = "**Crack detected**" if r["label"] == "Positive" else "**No crack detected**"
    detail = (f"Analysed as {n} tiles of {int(tile_size)}px, {n_crack} flagged as cracked."
              if n > 1 else "Analysed as a single patch.")
    summary = f"{verdict} — highest crack probability {p:.1%} (threshold {threshold:.2f}).\n\n{detail}"
    return draw_overlay(image, r["tiles"]), {"Crack": p, "No crack": 1 - p}, summary


with gr.Blocks(title="Concrete Crack Detection") as demo:
    gr.Markdown(
        "# Concrete Crack Detection\n"
        "Upload a photo of a concrete surface. Small images are classified as one patch; "
        "larger photos are split into tiles (the model was trained on 227×227 patches) "
        "and cracked tiles are highlighted in red.\n\n"
        "*Research demo trained on a single public dataset. Not a substitute for a structural inspection.*"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Concrete image")
            threshold = gr.Slider(0.05, 0.95, value=round(META["threshold"], 2), step=0.01,
                                  label="Decision threshold (lower = catch more cracks, more false alarms)")
            tile = gr.Slider(128, 512, value=DEFAULT_TILE, step=1, label="Tile size (px) for large photos")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Result")
            out_label = gr.Label(label="Crack probability (highest tile)")
            out_text = gr.Markdown()
    btn.click(analyse, [inp, threshold, tile], [out_img, out_label, out_text])
    inp.upload(analyse, [inp, threshold, tile], [out_img, out_label, out_text])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)

if __name__ == "__main__":
    demo.launch()
