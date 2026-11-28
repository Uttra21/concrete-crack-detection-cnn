# Concrete Crack Detection Using a Custom CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Uttra21/concrete-crack-detection-cnn/blob/main/Concrete_Crack_Detection.ipynb)
 After deploying, add: [![Hugging Face Space](https://img.shields.io/badge/🤗-Live%20demo-yellow)](https://huggingface.co/spaces/05Alice/concrete-crack-detection) -->

A PyTorch CNN that classifies concrete surface images as **cracked** or **crack-free**. The project includes a controlled study of how class imbalance and class-weighted loss affect crack recall, a command-line predictor, and a Gradio web app that localises cracks in full-size photos by scoring them tile by tile.

## Contents

```
Concrete_Crack_Detection.ipynb   training + experiment notebook (Colab-ready)
src/model.py                     model definition and inference helpers
predict.py                       command-line inference
app.py                           Gradio web app
deploy/push_to_space.py          one-command deploy to Hugging Face Spaces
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

<!-- Replace this table with the markdown table printed in section 10 of the notebook. -->

| Setup | Accuracy | Crack precision | Crack recall | F1 | Specificity | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|
| `balanced` | _run notebook_ | | | | | |
| `imbalanced` | | | | | | |
| `imbalanced_weighted` | | | | | | |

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
python app.py        # opens http://127.0.0.1:7860
```
<img width="631" height="206" alt="image" src="https://github.com/user-attachments/assets/ed7bc228-1024-4be7-b8cb-4aebee65a738" />

Cracked tiles are shaded red, and the threshold and tile size can be adjusted with sliders. 

## Deployment (Hugging Face Spaces, free)

1. Create a free account at [huggingface.co](https://huggingface.co) and a token with **write** access (Settings → Access Tokens).
2. Make sure `models/crack_cnn.pth` exists (from the notebook).
3. Run:

```bash
pip install huggingface_hub
huggingface-cli login
python deploy/push_to_space.py YOUR_HF_USERNAME/concrete-crack-detection
```

The script creates the Space, uploads only the files the app needs and prints the public URL. The Space runs on the free CPU tier; the model is 1.6 MB and answers in well under a second per photo.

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
