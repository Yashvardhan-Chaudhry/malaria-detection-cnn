# Malaria Detection using CNN

Deep learning model in TensorFlow that classifies malaria-infected red blood cells from microscopy images, with Grad-CAM heatmaps for clinical interpretability.

**Validation Accuracy:** 97.01% on the NIH Malaria Cell Images dataset (27,558 images)

---

## Problem

Malaria diagnosis traditionally requires manual microscopy by trained pathologists — a slow, expertise-bottlenecked process in resource-constrained settings. This project explores whether a small CNN can match expert-level classification on cell images and, critically, *show its reasoning* via Grad-CAM heatmaps so every prediction can be audited.

## Dataset

- **Source:** NIH Malaria Cell Images (via TensorFlow Datasets)
- **Size:** 27,558 RGB images, evenly split across two classes
- **Classes:** `Parasitized` (infected) vs. `Uninfected` (healthy)
- **Split:** 80% training / 20% validation

## Approach

**Architecture:** 4-block CNN (Conv → BatchNorm → ReLU → MaxPool), filter growth 32 → 64 → 128 → 256, followed by Global Average Pooling and a dense classifier head.

**Why GAP over Flatten:** Reduces dense-head parameters by ~20× (from ~4M to ~65K), prevents overfitting, and is translation-invariant — the design pattern used in modern CNNs (ResNet, MobileNet).

**Training:**
- Optimizer: Adam (lr = 1e-3)
- Loss: Binary cross-entropy
- Callbacks: EarlyStopping (patience=5, restore_best_weights), ReduceLROnPlateau (factor=0.5, patience=3)
- Augmentation: rotation ±15°, zoom ±10%, horizontal flip (training only — validation is rescale-only with `shuffle=False` to preserve confusion matrix alignment)
- Reproducibility: fixed seed (42) across `random`, `numpy`, `tensorflow`

## Results

- **Best Validation Accuracy:** 97.01%
- Training and validation curves stayed tightly coupled across 20 epochs — no overfitting
- Confusion matrix and per-class precision/recall in notebook

## Grad-CAM Interpretability

Implemented Grad-CAM (Selvaraju et al., ICCV 2017) from scratch using `tf.GradientTape`:
1. Forward pass through model, capture last conv layer output
2. Compute gradients of class score w.r.t. those feature maps
3. Global-average-pool the gradients to get importance weights
4. Weighted sum of feature maps → heatmap

Heatmaps consistently localized parasite ring-form inclusions inside infected cells — the same visual cue pathologists use. This is the interpretability layer required for clinical AI adoption.

## Files

- `Malaria_Detection_Final.ipynb` — Full pipeline (data → training → evaluation → Grad-CAM)
- `Malaria_Detection_Presentation.pptx` — Project presentation
- `requirements.txt` — Python dependencies

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Malaria_Detection_Final.ipynb
```

Notebook auto-downloads the NIH dataset via `tensorflow_datasets` on first run.

## References

- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017
- NIH Malaria Cell Images dataset

## Credits

Built by Yashvardhan Chaudhry as a deep-learning portfolio project. B.E. Computer Science, Thapar Institute (2024–2028).
