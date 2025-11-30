# Diabetic Retinopathy Detection: EfficientNet-B3 Ensemble with Cross-Validation

## 1. Introduction

Diabetic retinopathy (DR) is a leading cause of vision impairment and blindness worldwide. Early detection is critical for timely treatment and preventing disease progression. This project focuses on automated DR severity classification from retinal fundus images using deep learning. Our main objectives are:

- Build a robust classification pipeline capable of distinguishing DR severity levels (0–4).
- Utilize stratified cross-validation and model ensembling to improve generalization.
- Achieve strong performance on a held-out test split while maintaining reproducibility.

## 2. Literature Review (Optional)

Deep learning has become the de facto approach for retinal image analysis. CNN architectures such as ResNet and EfficientNet have shown strong performance on medical image classification tasks. EfficientNet, in particular, scales depth, width, and resolution in a principled way and has proved effective for fundus images at higher resolutions. Prior competitions (e.g., Kaggle Diabetic Retinopathy) demonstrated that larger input sizes, careful augmentation, and ensemble strategies can substantially improve Quadratic Weighted Kappa (QWK) metrics.

## 3. Materials and Methods

### 3.1 Data

**Data Availability:**

- Source: Kaggle Diabetic Retinopathy Detection dataset (public). Example reference: [Kaggle DR Detection](https://www.kaggle.com/competitions/diabetic-retinopathy-detection)
- Local Subset: `dataset_3500` containing 3,500 retinal images paired with labels from `trainLabels.csv`.

**Data Description:**

- Target variable: `level` ∈ {0,1,2,3,4} representing DR severity.
- We used a balanced subset (for evaluation splits) with 700 images in the held-out test split (140 per class).
- Class distribution (test split): each class has 140 images, ensuring balanced evaluation.

**Data Preprocessing:**

- Image reading via OpenCV and conversion to RGB.
- Resizing to 300×300.
- Normalization using ImageNet mean/std: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225].
- Augmentations (training only): horizontal/vertical flips, rotation (±15°), random brightness/contrast.
- Filtering labels to only images present on disk.

### 3.2 Training and Evaluation

**Model Selection:**

- Primary backbone: **EfficientNet-B3** (`torchvision.models.efficientnet_b3`) chosen for strong performance at 300×300 input resolution and parameter efficiency.
- Baseline explored: ResNet50 at 224×224 to establish initial performance.

**Training Strategy:**

- Cross-Validation: **5-fold stratified** CV on training data (excluding held-out test split).
- Ensemble: Soft-voting over the 5 fold models at inference time.
- Hyperparameters:
  - Image size: 300×300
  - Epochs: 50 per fold
  - Batch size: 8 (selected to fit GPU memory)
  - Optimizer: Adam
  - Learning rate: 0.001 (Cosine annealing scheduler)
  - Weight decay: 1e-4
- Checkpointing: Per-fold best model saved as `best_model_fold_{i}.pth` and intermediate `checkpoint_fold_{i}_epoch_{e}.pth`.
- Reproducibility: Fixed random seed = 42; saved test split to `outputs/test_split.csv`.

**Model Evaluation Metrics:**

- Primary: **Quadratic Weighted Kappa (QWK)** — standard for ordinal DR grading.
- Secondary: accuracy, per-class precision/recall/F1, and confusion matrix.
- Reporting: Ensemble predictions computed by averaging per-class probabilities across folds.

## 4. Results

**Cross-Validation (Validation within folds):**

- Mean QWK across 5 folds: ~**0.7775** (Std ~0.0109).

**Held-out Test Set (Ensemble):**

- Test split size: 700 images (balanced at 140 per class).
- **Test QWK:** **0.9091**.
- Overall accuracy: ~75%.
- Confusion matrix: saved at `evaluation/confusion_matrix_ensemble_test.png`.

**Observations:**

- Severe (Level 3) and Proliferative (Level 4) classes show high recall, aligning with clinical priorities to minimize missed high-severity cases.
- Level 0 (No DR) shows good recall; precision can be affected by overlapping mild features.

## 5. Discussion

### 5.1 Limitations

- **Dataset Size:** Training from a 3,500-image subset limits the upper bound of performance compared to full datasets.
- **Computational Constraints:** EfficientNet-B3 at 300×300 increases GPU memory and training time; constrained batch sizes can slow convergence.
- **Domain Variability:** Fundus images come from different devices/clinics; domain shift can affect generalization.

### 5.2 Improvements

- **More Data:** Incorporate additional labeled images to improve robustness, especially for borderline cases.
- **Advanced Augmentation:** Use color jitter, CLAHE, random cropping/padding, and cutout/mixup to combat overfitting.
- **Hyperparameter Tuning:** Explore differential learning rates, longer cosine schedules with warm restarts, and weight decay sweeps.
- **Architectures:** Experiment with EfficientNet-B4/B5 (with careful memory management) or vision transformers tailored for medical imaging.
- **Post-Processing:** Calibrate outputs (e.g., temperature scaling) and consider ordinal regression approaches to respect label ordering.

---

### Reproducibility & Commands

```bash
# Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train with held-out test split
echo "Using dataset_3500 and seed=42"
python src/main.py --data-dir dataset_3500 --test-split-ratio 0.2 --epochs 50 --batch-size 8 --image-size 300 --backbone efficientnet_b3

# Evaluate ensemble on held-out test
python src/evaluate.py --data-dir dataset_3500 --test-file outputs/test_split.csv --backbone efficientnet_b3 --image-size 300 --batch-size 8 --ensemble
```
