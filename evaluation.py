"""
evaluate.py
-----------
Evaluates the trained model on the validation set.
Outputs:
  - Overall accuracy
  - Per-class Precision, Recall, F1
  - Confusion matrix
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import get_dataloaders
from model import build_model


# ── Constants ──────────────────────────────────────────────────────────────────

BATCH_SIZE = 32
SAVE_PATH  = "best_model.pth"


# ── Load model from checkpoint ─────────────────────────────────────────────────

def load_model(checkpoint_path, num_classes=7, device="cpu"):
    """
    Load the saved model weights from training.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_model(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    class_names = checkpoint["class_names"]
    print(f"Loaded model from epoch {checkpoint['epoch']}  "
          f"(val_acc={checkpoint['val_acc']:.4f})")
    return model, class_names


# ── Run inference on val set ───────────────────────────────────────────────────

def get_predictions(model, loader, device):
    """
    Run the model on the entire val set.
    Returns two lists: all true labels and all predicted labels.
    """
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)      # convert logits to probabilities
            preds  = probs.argmax(dim=1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


# ── Print classification report ───────────────────────────────────────────────

def print_report(true_labels, pred_labels, class_names):
    """
    Print per-class Precision, Recall, F1-score and overall accuracy.
    """
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(
        true_labels, pred_labels,
        target_names=class_names,
        digits=4
    ))


# ── Plot confusion matrix ──────────────────────────────────────────────────────

def plot_confusion_matrix(true_labels, pred_labels, class_names, save_path="confusion_matrix.png"):
    """
    Plot and save a heatmap of the confusion matrix.
    Rows = true labels, Columns = predicted labels.
    """
    cm = confusion_matrix(true_labels, pred_labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix — X-ray Bone Classifier", fontsize=14, pad=15)
    plt.ylabel("True Label",      fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Confusion matrix saved to: {save_path}")


# ── Main evaluate function ─────────────────────────────────────────────────────

def evaluate(data_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data (val split only)
    dataloaders, class_names = get_dataloaders(data_dir, batch_size=BATCH_SIZE)
    val_loader = dataloaders["val"]

    # Load trained model
    model, class_names = load_model(SAVE_PATH, num_classes=len(class_names), device=device)

    # Get predictions
    print("\nRunning inference on validation set...")
    true_labels, pred_labels = get_predictions(model, val_loader, device)

    # Results
    print_report(true_labels, pred_labels, class_names)
    plot_confusion_matrix(true_labels, pred_labels, class_names)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR = "data"   # change this to your actual path
    evaluate(DATA_DIR)