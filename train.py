# train.py
# ─────────────────────────────────────────────
# Local YOLOv8 Training Script (CPU Friendly)
# Target Accuracy: 85%+ mAP50
# ─────────────────────────────────────────────

import yaml
import torch
from ultralytics import YOLO
from pathlib import Path

# ── CONFIG ──────────────────────────────────
DATASET_PATH = "./dataset"
MODEL_SIZE   = "yolov8s.pt"      # best balance for CPU
EPOCHS       = 150               # enough for convergence
IMG_SIZE = 768
BATCH        = 4              # CPU safe
PROJECT      = "runs/train"
RUN_NAME     = "grain_v1"
PATIENCE     = 35
WORKERS      = 4
# ────────────────────────────────────────────


def check_dataset():
    yaml_path = Path(DATASET_PATH) / "data.yaml"

    if not yaml_path.exists():
        print("ERROR: data.yaml not found!")
        return False

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    print("\nDataset Info")
    print("-" * 40)
    print("Classes :", data.get("names"))
    print("Count   :", data.get("nc"))

    for split in ["train", "valid", "test"]:
        split_path = Path(DATASET_PATH) / split / "images"
        if split_path.exists():
            count = len(list(split_path.glob("*.jpg"))) + len(list(split_path.glob("*.png")))
            print(f"{split:6s}: {count} images")

    data["path"] = str(Path(DATASET_PATH).resolve())

    with open(yaml_path, "w") as f:
        yaml.dump(data, f)

    print("\ndata.yaml path fixed")
    return True


def train():

    print("\nGrain Detection - YOLOv8 CPU Training")
    print("=" * 50)

    if torch.cuda.is_available():
        print("GPU detected:", torch.cuda.get_device_name(0))
    else:
        print("Running on CPU (expected slower training)")

    if not check_dataset():
        return

    yaml_path = str((Path(DATASET_PATH) / "data.yaml").resolve())

    print("\nLoading model:", MODEL_SIZE)
    model = YOLO(MODEL_SIZE)

    print("\nStarting training...\n")

    results = model.train(

        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device="cpu",

        project=PROJECT,
        name=RUN_NAME,

        patience=PATIENCE,

        # CPU friendly augmentations
        augment=True,
        fliplr=0.5,
        flipud=0.1,
        degrees=8,
        translate=0.08,
        scale=0.4,

        mosaic=0.8,
        mixup=0.1,

        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.3,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,

        workers=WORKERS,
        cache='ram',

        save=True,
        save_period=25,

        val=True,
        plots=True,
        verbose=True
    )

    best_model = f"{PROJECT}/{RUN_NAME}/weights/best.pt"

    print("\n" + "=" * 50)
    print("Training Finished")
    print("Best model:", best_model)
    print("Results graph:", f"{PROJECT}/{RUN_NAME}/results.png")

    metrics = results.results_dict

    print("\nFinal Metrics")
    print("-" * 40)
    print("mAP50     :", round(metrics.get("metrics/mAP50(B)", 0), 3))
    print("mAP50-95  :", round(metrics.get("metrics/mAP50-95(B)", 0), 3))
    print("Precision :", round(metrics.get("metrics/precision(B)", 0), 3))
    print("Recall    :", round(metrics.get("metrics/recall(B)", 0), 3))


if __name__ == "__main__":
    train()