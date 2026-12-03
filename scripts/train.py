import argparse

from ultralytics import YOLO
from data_utils import ROOT, quick_dataset_yaml, resolved_dataset_yaml

p = argparse.ArgumentParser(description="Train a six-class waste detector")
p.add_argument("--data", default="configs/waste.yaml")
p.add_argument("--weights", default="yolo11n.pt", help="Ultralytics pretrained detection checkpoint")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--device", default=None, help="Examples: 0, cpu, mps")
p.add_argument("--quick", action="store_true", help="One-epoch balanced smoke model; low accuracy, not for evaluation")
a = p.parse_args()
model = YOLO(a.weights)
if a.quick:
    print("QUICK MODE: one epoch on a small balanced sample. This checkpoint is for a demo smoke run, not reliable sorting.")
    with quick_dataset_yaml(a.data) as (data_yaml, train_count, val_count):
        print(f"Quick sample: {train_count} train images, {val_count} validation images, 320 px.")
        model.train(data=str(data_yaml), epochs=1, imgsz=320, batch=16, device=a.device,
                    project=str(ROOT / "runs" / "waste"), name="quick-demo", exist_ok=True,
                    workers=0, plots=False, mosaic=0, close_mosaic=0, seed=42)
else:
    with resolved_dataset_yaml(a.data) as data_yaml:
        model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    project=str(ROOT / "runs" / "waste"), name="detector", exist_ok=True)
