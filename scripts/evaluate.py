import argparse
from ultralytics import YOLO
from data_utils import resolved_dataset_yaml

p = argparse.ArgumentParser(description="Evaluate a trained waste detector")
p.add_argument("--weights", default="models/best.pt")
p.add_argument("--data", default="configs/waste.yaml")
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--device", default=None)
a = p.parse_args()
model = YOLO(a.weights)
with resolved_dataset_yaml(a.data) as data_yaml:
    metrics = model.val(data=str(data_yaml), imgsz=a.imgsz, device=a.device)
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
