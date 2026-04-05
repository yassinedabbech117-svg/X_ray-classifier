# 🦴 X-Ray Bone Classifier

A custom Convolutional Neural Network (CNN) built from scratch with PyTorch to classify bone X-ray images into 7 categories. Achieves **95% accuracy** on the validation set after only 13 epochs.

---

## 📋 Classes

The model classifies X-ray images into the following bone types:

| Class | Train Images | Val Images |
|-------|-------------|------------|
| ELBOW | 4,931 | 465 |
| FINGER | 5,106 | 461 |
| FOREARM | 1,825 | 301 |
| HAND | 5,543 | 460 |
| HUMERUS | 1,272 | 288 |
| SHOULDER | 8,379 | 563 |
| WRIST | 9,756 | 659 |
| **Total** | **36,812** | **3,197** |

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Overall Accuracy | **95.03%** |
| Macro F1 | 0.9439 |
| Weighted F1 | 0.9500 |

### Per-class F1 scores

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| ELBOW | 0.9304 | 0.9484 | 0.9393 |
| FINGER | 0.9587 | 0.9566 | 0.9577 |
| FOREARM | 0.9140 | 0.8472 | 0.8793 |
| HAND | 0.9590 | 0.9652 | 0.9621 |
| HUMERUS | 0.9336 | 0.9271 | 0.9303 |
| SHOULDER | 0.9670 | 0.9893 | 0.9781 |
| WRIST | 0.9605 | 0.9605 | 0.9605 |

---

## 🏗️ Model Architecture

Custom CNN built with `nn.Sequential` — no pretrained weights, trained from scratch.

```
Input (1, 128, 128)
      │
      ▼
Conv2d(1→32)   + BatchNorm + ReLU + MaxPool   →  (32, 64, 64)
Conv2d(32→64)  + BatchNorm + ReLU + MaxPool   →  (64, 32, 32)
Conv2d(64→128) + BatchNorm + ReLU + MaxPool   → (128, 16, 16)
Conv2d(128→256)+ BatchNorm + ReLU + MaxPool   → (256,  8,  8)
Conv2d(256→256)+ BatchNorm + ReLU + AdaptivePool → (256, 4, 4)
      │
      ▼
Flatten → Linear(4096→512) → ReLU → Dropout(0.5)
      │
      ▼
Linear(512→7) → Softmax
```

---

## 📁 Project Structure

```
X_ray_classifier/
│
├── data/
│   ├── train/
│   │   ├── ELBOW/
│   │   ├── FINGER/
│   │   └── ...
│   └── val/
│       ├── ELBOW/
│       ├── FINGER/
│       └── ...
│
├── preprocessing.py   # data loading & augmentation
├── model.py           # custom CNN architecture
├── train.py           # training loop + weighted loss
├── evaluation.py      # accuracy, F1, confusion matrix
├── inference.py       # single image prediction
├── main.py            # pipeline entry point
│
├── best_model.pth     # saved model checkpoint (after training)
├── confusion_matrix.png
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/yassinedabbech117-svg/xray-bone-classifier.git
cd xray-bone-classifier

pip install torch torchvision
pip install scikit-learn seaborn matplotlib Pillow
```

> Make sure you have the **CUDA version of PyTorch** installed if you want GPU acceleration.
> Check at [pytorch.org](https://pytorch.org/get-started/locally/)

---

## 🚀 Usage

### Train the model
```bash
python main.py --mode train
```

### Evaluate on validation set
```bash
python main.py --mode evaluate
```

### Run full pipeline (inspect + train + evaluate)
```bash
python main.py --mode all
```

### Predict a single X-ray image
```bash
python inference.py --image path/to/xray.jpg
```

**Example output:**
```
========================================
  Image      : hand_test.jpg
  Prediction : HAND
  Confidence : 97.43%
========================================

  All probabilities:
  ELBOW         0.21%
  FINGER        0.88%
  FOREARM       0.31%
  HAND         97.43%  ██████████████████████████████ <-- predicted
  HUMERUS       0.72%
  SHOULDER      0.21%
  WRIST         0.24%
```

---

## 🔧 Configuration

Key parameters can be changed at the top of each file:

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `IMAGE_SIZE` | `preprocessing.py` | 128 | Input image size |
| `BATCH_SIZE` | `preprocessing.py` | 32 | Batch size |
| `NUM_EPOCHS` | `train.py` | 30 | Training epochs |
| `LEARNING_RATE` | `train.py` | 1e-3 | Initial learning rate |
| `DROPOUT` | `train.py` | 0.5 | Dropout rate |
| `DATA_DIR` | `main.py` | `"data"` | Path to dataset |

---

## 💡 Key Design Decisions

- **Grayscale input (1 channel)** — X-rays are grayscale by nature, no need to convert to RGB
- **Weighted loss** — dataset is imbalanced (HUMERUS has 7x fewer images than WRIST), so `NLLLoss` with inverse-frequency weights is used to prevent the model ignoring rare classes
- **ReduceLROnPlateau scheduler** — halves the learning rate if val accuracy doesn't improve for 3 epochs
- **No pretrained model** — architecture and weights built entirely from scratch

---


## 📄 License

MIT License — feel free to use and modify.
