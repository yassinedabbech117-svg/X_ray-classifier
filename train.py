"""
train.py
--------
Training loop for X-ray bone classification.
Handles class imbalance via weighted CrossEntropyLoss.
Model outputs raw logits for numerical stability.
Saves the best model based on validation accuracy.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from preprocessing import get_dataloaders
from model import build_model, count_parameters


# ── Constants ──────────────────────────────────────────────────────────────────

NUM_CLASSES   = 7
NUM_EPOCHS    = 30
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
DROPOUT       = 0.5
SAVE_PATH     = "best_model.pth"


# ── Class weights (inverse frequency) ─────────────────────────────────────────

def compute_class_weights(dataloaders, num_classes, device):
    """
    Compute per-class weights = 1 / class_count, then normalize.
    Penalizes the model more for misclassifying rare classes
    like HUMERUS (1272) vs WRIST (9756).
    """
    counts = torch.zeros(num_classes)
    for _, labels in dataloaders["train"]:
        for label in labels:
            counts[label] += 1

    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes   # normalize
    return weights.to(device)


# ── Training & validation for one epoch ───────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss   = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds    = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return total_loss / total, correct / total


# ── Main train function ────────────────────────────────────────────────────────

def train(data_dir: str):
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Data
    dataloaders, class_names = get_dataloaders(data_dir, batch_size=BATCH_SIZE)
    print(f"Classes: {class_names}\n")

    # Model
    model = build_model(num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}\n")

    # Weighted CrossEntropyLoss to handle class imbalance
    class_weights = compute_class_weights(dataloaders, NUM_CLASSES, device)
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights]}\n")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer + scheduler
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, verbose=True
    )

    # Training loop
    best_val_acc = 0.0

    print(f"{'Epoch':<8} {'Train Loss':<14} {'Train Acc':<14} {'Val Loss':<14} {'Val Acc':<12} {'LR'}")
    print("-" * 72)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, dataloaders["train"], criterion, optimizer, device)
        val_loss,   val_acc   = validate(model, dataloaders["val"], criterion, device)

        scheduler.step(val_acc)

        lr = optimizer.param_groups[0]["lr"]
        print(f"{epoch:<8} {train_loss:<14.4f} {train_acc:<14.4f} {val_loss:<14.4f} {val_acc:<12.4f} {lr:.6f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     val_acc,
                "class_names": class_names,
            }, SAVE_PATH)
            print(f"  --> Best model saved (val_acc={val_acc:.4f})")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {SAVE_PATH}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR = "data"   # change this to your actual path
    train(DATA_DIR)