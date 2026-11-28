# Concrete Crack Detection Using a Custom CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Uttra21/concrete-crack-detection-cnn/blob/main/Concrete_Crack_Detection.ipynb)
[![Live demo](https://img.shields.io/badge/Live%20demo-runs%20in%20your%20browser-c8321e)](https://uttra21.github.io/concrete-crack-detection-cnn/)

A PyTorch CNN that classifies concrete surface images as **cracked** or **crack-free**. The project includes a controlled study of how class imbalance and class-weighted loss affect crack recall, a command-line predictor, and a [live web demo](https://uttra21.github.io/concrete-crack-detection-cnn/) that runs the model in the browser and localises cracks in full-size photos by scoring them tile by tile.

## Contents

```
Concrete_Crack_Detection.ipynb   training + experiment notebook (Colab-ready)
src/model.py                     model definition and inference helpers
predict.py                       command-line inference
app.py                           Gradio web app (run locally)
docs/                            browser demo (ONNX Runtime Web), served by GitHub Pages
deploy/export_onnx.py            converts the checkpoint for the browser demo
deploy/update_readme_results.py  fills the results table below from results/
models/                          trained checkpoint (crack_cnn.pth)
results/                         figures and metric tables produced by the notebook
```

## Dataset

[Concrete Crack Images for Classification](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification) — 40,000 RGB patches of 227×227 px (20,000 cracked, 20,000 crack-free), licensed CC BY 4.0. The images originate from Özgenel, Ç.F. & Sorguç, A.G. (2018), *"Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings"*, ISARC 2018.

A random sample of 4,000 images per class is split 70 / 15 / 15 (stratified, fixed seed) into train, validation and test sets. Set `N_PER_CLASS = None` in the notebook to use all 40,000.

![Dataset samples](results/dataset_samples.png)

## Model

| Layer block | Output |
|---|---|
| Conv 3×3 (32) → BatchNorm → ReLU → MaxPool | 64×64 |
| Conv 3×3 (64) → BatchNorm → ReLU → MaxPool | 32×32 |
| Conv 3×3 (128) → BatchNorm → ReLU → MaxPool | 16×16 |
| Conv 3×3 (256) → BatchNorm → ReLU → Global average pool | 256 |
| Dropout 0.3 → Linear | 2 classes |

389,890 trainable parameters. Input 128×128, augmented with flips, 90° rotations and brightness/contrast jitter. Adam (lr 1e-3) with cosine decay, 8 epochs, best epoch chosen by validation loss.

## Class-imbalance experiment

Cracks are rare in real inspection data, so the notebook tests what happens when the training set contains far fewer crack images, and whether class-weighted loss recovers crack recall.

| Setup | Training data | Loss |
|---|---|---|
| `balanced` | 2,800 crack / 2,800 no-crack | Cross-entropy |
| `imbalanced` | 560 crack / 2,800 no-crack | Cross-entropy |
| `imbalanced_weighted` | 560 crack / 2,800 no-crack | Class-weighted cross-entropy (weights 0.6 / 3.0) |

`imbalanced` and `imbalanced_weighted` train on identical images, so the difference between them is the effect of the weighting alone. Each setup is trained with three random seeds and results are reported as mean ± standard deviation on the same 1,200-image test set.

## Results

<!-- RESULTS:START -->
Mean ± standard deviation over 3 seeds (0, 1, 2). Percentages except the last two columns, which count test images.

| Setup | Accuracy | Crack precision | Crack recall | F1 | Specificity | Avg. precision | Missed cracks | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced` | 99.67 ± 0.00 | 99.83 ± 0.00 | 99.50 ± 0.00 | 99.67 ± 0.00 | 99.83 ± 0.00 | 99.90 ± 0.03 | 3.0 ± 0.0 | 1.0 ± 0.0 |
| `imbalanced` | 98.11 ± 0.46 | 99.83 ± 0.00 | 96.39 ± 0.92 | 98.08 ± 0.48 | 99.83 ± 0.00 | 99.90 ± 0.03 | 21.7 ± 5.5 | 1.0 ± 0.0 |
| `imbalanced_weighted` | 99.25 ± 0.00 | 99.66 ± 0.17 | 98.83 ± 0.17 | 99.25 ± 0.00 | 99.67 ± 0.17 | 99.79 ± 0.10 | 7.0 ± 1.0 | 2.0 ± 1.0 |

### Key findings

- Cutting crack images to 20% of the training set (560 vs 2,800) dropped crack recall from 99.5% to 96.4%, with about 22 of 600 test cracks missed, and made results less stable across seeds.
- Class-weighted loss on the same imbalanced data recovered recall to 98.8%, cutting missed cracks by about two thirds (≈22 → 7) at the cost of roughly one extra false alarm.
- Precision stayed above 99.6% in every setup, so imbalance mainly hurt recall, which matters most for inspection, where a missed crack costs more than a false alarm.
<!-- RESULTS:END -->

![Confusion matrices](results/confusion_matrices.png)

![Precision-recall curves](results/precision_recall_curve.png)

![Recall and precision per seed](results/seed_spread.png)

Further figures: [training curves](results/training_curves.png), [misclassified test images](results/misclassified.png). Per-run metrics are in [`results/metrics_all_runs.csv`](results/metrics_all_runs.csv).

### Deployment threshold

The exported model uses a decision threshold chosen on the validation set: the highest threshold that keeps crack recall at or above 99.5%. The threshold is stored in the checkpoint and used by both `predict.py` and the web app.

## Usage

### Train

Open the notebook in Colab with the badge above, select a T4 GPU runtime, add a Kaggle API token as a Colab secret named `KAGGLE_API_TOKEN`, and run all cells. The final cell downloads a zip containing `results/` and `models/crack_cnn.pth`; unzip it into this repository.

To run locally instead:

```bash
pip install -r requirements.txt
# download and unzip the dataset into ./concrete_defects (Positive/ and Negative/)
jupyter notebook Concrete_Crack_Detection.ipynb
```

### Predict from the command line

```bash
python predict.py path/to/image.jpg
python predict.py path/to/folder/ --json
python predict.py photo.jpg --threshold 0.3     # more sensitive
```

Images up to about 340 px are classified as a single patch. Larger photos are split into 227×227 tiles (the scale of the training data) and an image counts as cracked if any tile is.

### Run the web app

```bash
python app.py        # Gradio version, opens http://127.0.0.1:7860
```

Upload a photo. Cracked tiles are shaded red, and the threshold and tile size can be adjusted with sliders. Put a few `.jpg` files in `examples/` to show clickable examples.

## Deployment (GitHub Pages, free)

The live demo is a static page in `docs/`. The model is exported to ONNX and runs in the visitor's browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so there is no server to pay for or keep awake, and uploaded photos never leave the visitor's device.

After retraining:

```bash
pip install onnx onnxscript onnxruntime
python deploy/export_onnx.py      # writes docs/model.onnx and docs/model.json, checks them against PyTorch
git add docs && git commit -m "Update demo model" && git push
```

GitHub Pages is enabled under **Settings → Pages → Deploy from a branch → `main` / `docs`**.

## Limitations

- **Near-duplicate leakage.** The 40,000 patches were cropped from a few hundred high-resolution photos, and the dataset does not record which photo each patch came from. A random split places crops of the same surface in both train and test, which inflates the test scores. The results measure in-distribution performance, not generalisation to new structures.
- The dataset covers one campus's buildings under similar lighting. Performance on other concrete types, surface finishes, stains, joints or shadows has not been measured.
- Tile-level classification gives coarse localisation only. Pixel-level crack width or length would need a segmentation model.

## Future work

- Group-aware splitting or an independent test set from a different source (e.g. SDNET2018).
- Transfer learning (ResNet-18, EfficientNet-B0) as a comparison baseline.
- Focal loss and oversampling as alternatives to class weighting.
- Crack segmentation for width and length estimation.

## Disclaimer

Developed for academic and educational purposes. Reported performance applies to the dataset described above and is not a guarantee of performance in real-world structural inspection.
