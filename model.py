"""
model.py
--------
Custom CNN for X-ray bone classification.
Written in pure nn.Sequential style — every layer listed explicitly.
Input : (batch, 1, 128, 128)
Output: (batch, 7) logits
"""

import torch
import torch.nn as nn


# ── Model ──────────────────────────────────────────────────────────────────────

class BoneXRayCNN(nn.Module):
    def __init__(self, num_classes=7, dropout=0.5):
        super().__init__()

        self.model = nn.Sequential(

            # ── Block 1 ──────────────────────────── 128x128 -> 64x64
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ── Block 2 ──────────────────────────── 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ── Block 3 ──────────────────────────── 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ── Block 4 ──────────────────────────── 16x16 -> 8x8
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ── Block 5 ──────────────────────────── 8x8 -> 4x4
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),

            # ── Flatten ───────────────────────────── (B, 256, 4, 4) -> (B, 4096)
            nn.Flatten(),

            # ── Fully connected 1 ─────────────────── 4096 -> 512
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),

            # ── Fully connected 2 (output) ────────── 512 -> 7
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.model(x)


# ── Helpers ────────────────────────────────────────────────────────────────────

def build_model(num_classes=7, dropout=0.5):
    return BoneXRayCNN(num_classes=num_classes, dropout=dropout)


def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


# ── Sanity check ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo_model = build_model(num_classes=7)

    dummy  = torch.zeros(4, 1, 128, 128)
    output = demo_model(dummy)

    print(f"Input  shape : {dummy.shape}")
    print(f"Output shape : {output.shape}        <- should be (4, 7)")
    print("Output type  : logits (not probabilities)")
    print(f"Trainable params: {count_parameters(demo_model):,}")
    print("\nModel architecture:")
    print(demo_model)