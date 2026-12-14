# AI-Assisted Pneumonia Detection from Medical Imaging

A PyTorch-based semantic segmentation project for detecting and visualizing pneumonia-affected regions in chest X-ray images using a **U-Net** architecture with a **ResNet34** encoder.

---

## Sample Prediction Result

![Prediction Result](prediction_result.png)

*Comparison of the original chest X-ray (left), predicted binary mask (center), and clinical overlay (right).*

---

## Project Overview

This repository contains the end-to-end pipeline for preprocessing, training, and evaluating the segmentation model:

- `check_data.py` — Verifies dataset directory structure and image counts.
- `generate_masks.py` — Generates approximate binary masks using pixel-intensity thresholding and morphological operations.
- `dataset.py` — Custom PyTorch `Dataset` class and Albumentations data augmentation pipeline.
- `train.py` — Model training script using Binary Dice Loss and Adam optimizer.
- `evaluate.py` — Runs inference on sample X-ray images and saves the 3-panel visualization.
- `test_dataset.py` — Sanity check script to verify tensor dimensions from the DataLoader.

---

## Model & Training Details

- **Architecture:** U-Net (`resnet34` pretrained encoder)
- **Task:** Binary Semantic Segmentation (Pneumonia Opacity Localization)
- **Loss Function:** Dice Loss
- **Optimizer:** Adam (`lr = 1e-4`)
- **Framework:** PyTorch & `segmentation_models_pytorch`
- **Input Resolution:** 256 × 256 pixels (Grayscale)

---

## Dataset Setup

> **Note:** The dataset is not included in this repository due to file size limits. You need to download it manually before running the scripts.
1. Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle.
2. Extract and place the images into the following directory structure:

```text
data/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

---

## How to Run 

1. Install depedencies:
```
pip install -r requirements.txt
```

2. Verify dataset & generate pseudo-masks:
```
python check_data.py
python generate_masks.py
```

3. Train the U-Net model:
```
python train.py
```

4. Evaluate & generate visual output:
```
python evaluate.py
```

---

## Disclaimer & Future Improvements

1. Disclaimer: The training masks in this project are generated via automated intensity thresholding rather than expert radiologist annotations. This repository is built for educational and experimental purposes, not clinical diagnosis.

2. Future Improvements:

- Train on radiologist-annotated datasets (e.g., RSNA Pneumonia Detection Challenge).

- Integrate automated lung-field segmentation prior to lesion detection to eliminate false positives on ribs and soft tissue.

- Add a validation split and compute quantitative test metrics (Mean Dice Score & IoU).