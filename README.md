# Deep Learning for Pneumonia Chest X‑Ray Classification

This project trains and compares convolutional neural networks for binary classification of chest X‑ray images into **NORMAL** vs **PNEUMONIA**, then interprets model predictions using Grad‑CAM.

## Project Overview

The code follows a full deep learning workflow for medical image classification:

- Load and preprocess chest X‑ray images into PyTorch datasets and dataloaders.
- Train a **shallow CNN** as a baseline.
- Train a **deeper CNN** with additional convolutional blocks and fully connected layers.
- Fine‑tune a **pretrained MobileNetV2** model for transfer learning.
- Evaluate each model on a held‑out test set using ROC curves and AUC.
- Use **Grad‑CAM** to visualize which image regions MobileNet focuses on when predicting pneumonia.
