"""
main.py
-------
Entry point for the X-ray bone classification project.
Controls the full pipeline:
    1. Inspect data
    2. Train model
    3. Evaluate model

Usage:
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode all
"""

import argparse

from preprocessing import inspect_data
from train import train
from evaluation import evaluate


# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR = "data"   # change this to your actual data path


# ── Pipeline ───────────────────────────────────────────────────────────────────

def main(mode: str):

    if mode == "inspect":
        print("=" * 60)
        print(" STEP 1 — DATA INSPECTION")
        print("=" * 60)
        inspect_data(DATA_DIR)

    elif mode == "train":
        print("=" * 60)
        print(" STEP 1 — DATA INSPECTION")
        print("=" * 60)
        inspect_data(DATA_DIR)

        print("\n" + "=" * 60)
        print(" STEP 2 — TRAINING")
        print("=" * 60)
        train(DATA_DIR)

    elif mode == "evaluate":
        print("=" * 60)
        print(" STEP 3 — EVALUATION")
        print("=" * 60)
        evaluate(DATA_DIR)

    elif mode == "all":
        print("=" * 60)
        print(" STEP 1 — DATA INSPECTION")
        print("=" * 60)
        inspect_data(DATA_DIR)

        print("\n" + "=" * 60)
        print(" STEP 2 — TRAINING")
        print("=" * 60)
        train(DATA_DIR)

        print("\n" + "=" * 60)
        print(" STEP 3 — EVALUATION")
        print("=" * 60)
        evaluate(DATA_DIR)

    else:
        print(f"Unknown mode: '{mode}'")
        print("Choose from: inspect | train | evaluate | all")


# ── Argument parser ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="X-ray Bone Classifier")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["inspect", "train", "evaluate", "all"],
        help="Pipeline mode to run (default: all)"
    )
    args = parser.parse_args()
    main(args.mode)