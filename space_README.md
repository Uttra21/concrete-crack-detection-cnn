---
title: Concrete Crack Detection
emoji: 🧱
colorFrom: gray
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
short_description: Detect and localise cracks in concrete surface photos
---

# Concrete Crack Detection

A custom CNN (~390k parameters, PyTorch) trained on the
[Concrete Crack Images for Classification](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification)
dataset. Large photos are split into 227×227 tiles and cracked tiles are highlighted.

Source code and training notebook: https://github.com/Uttra21/concrete-crack-detection-cnn

Research demo. Not a substitute for a structural inspection.
