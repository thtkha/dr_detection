# Diabetic Retinopathy Detection

Automated detection of diabetic retinopathy from retinal images using deep learning.

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data Structure

```
dr_detection/
├── sample/              # Sample images (for local testing)
├── trainLabels.csv      # Training labels
├── sampleSubmission.csv # Submission format
└── src/                 # Source code
```

## Usage

### Training
```bash
python src/main.py --data-dir ./sample --epochs 10 --batch-size 16
```

### Evaluation
```bash
python src/evaluate.py --model-path checkpoints/best_model.pth
```