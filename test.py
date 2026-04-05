"""
inference.py
------------
Give it a single X-ray image and it prints the predicted bone + confidence.

Usage:
    python inference.py --image path/to/xray.jpg
"""

import argparse
import torch
from torchvision import transforms
from PIL import Image

from model import build_model


# ── Constants ──────────────────────────────────────────────────────────────────

IMAGE_SIZE  = 128
CHECKPOINT  = "best_model.pth"


# ── Transform (same as val — no augmentation) ──────────────────────────────────

def get_inference_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


# ── Load model ─────────────────────────────────────────────────────────────────

def load_model(checkpoint_path, device):
    checkpoint  = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    model       = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, class_names


# ── Predict ────────────────────────────────────────────────────────────────────

def predict(image_path: str):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(CHECKPOINT, device)
    transform = get_inference_transform()

    # Load and preprocess image
    image  = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)  # add batch dim -> (1, 1, 128, 128)

    # Inference
    with torch.no_grad():
        logits = model(tensor)                         # (1, 7) raw logits
        probs = torch.softmax(logits, dim=1)           # convert to probabilities

    probs      = probs.squeeze(0)                      # (7,)
    confidence, pred_idx = probs.max(dim=0)
    pred_class = class_names[pred_idx.item()]

    # Print result
    print("\n" + "=" * 40)
    print(f"  Image      : {image_path}")
    print(f"  Prediction : {pred_class}")
    print(f"  Confidence : {confidence.item() * 100:.2f}%")
    print("=" * 40)

    # Print all class probabilities
    print("\n  All probabilities:")
    for i, name in enumerate(class_names):
        bar    = "█" * int(probs[i].item() * 30)
        marker = " <-- predicted" if i == pred_idx.item() else ""
        print(f"  {name:<12} {probs[i].item()*100:6.2f}%  {bar}{marker}")
    print()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="X-ray Bone Inference")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the X-ray image file"
    )
    args = parser.parse_args()
    predict(args.image)