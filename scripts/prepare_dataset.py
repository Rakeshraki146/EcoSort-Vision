"""Download GARBAGE CLASSIFICATION 3 v1 and map it into this project's YOLO layout.

Set ROBOFLOW_API_KEY locally, or pass --source-dir after a manual YOLOv8 export.
BIODEGRADABLE remains Biodegradable; it is never relabeled Trash.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "garbage-classification-3-v1"
DEST = ROOT / "data" / "waste"
STAGING = ROOT / "data" / ".waste-prepared-staging"
BACKUP = ROOT / "data" / ".waste-prepared-backup"
PROJECT_CLASSES = {"plastic": 0, "metal": 1, "glass": 2, "paper": 3, "cardboard": 4, "biodegradable": 5}
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp"}


def load_class_names(data_yaml: Path) -> dict[int, str]:
    config = yaml.safe_load(data_yaml.read_text())
    names = config.get("names")
    if isinstance(names, list):
        return {i: str(name).strip() for i, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(i): str(name).strip() for i, name in names.items()}
    raise ValueError(f"No class names found in {data_yaml}")


def find_split(root: Path, aliases: tuple[str, ...]):
    for split in aliases:
        for image_dir in (root / split / "images", root / split):
            if image_dir.is_dir() and any(p.is_file() and p.suffix.lower() in SUPPORTED_IMAGES for p in image_dir.iterdir()):
                label_dir = root / split / "labels" if image_dir == root / split / "images" else root / "labels" / split
                if not label_dir.is_dir():
                    label_dir = image_dir.parent / "labels"
                return split, image_dir, label_dir
    return None


def remap_label(label_path: Path, source_names: dict[int, str], destination: Path) -> tuple[int, int]:
    rows: list[str] = []
    skipped_degenerate = 0
    for line_number, raw in enumerate(label_path.read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields, got {len(fields)}")
        try:
            source_id = int(fields[0])
            coords = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number}: class id and box values must be numeric") from exc
        if source_id not in source_names:
            raise ValueError(f"{label_path}:{line_number}: source class id {source_id} is absent from data.yaml")
        source_class = source_names[source_id].strip().lower()
        if source_class not in PROJECT_CLASSES:
            raise ValueError(f"Unsupported source class '{source_names[source_id]}' in {label_path}; refusing to silently drop or mislabel it")
        if any(not math.isfinite(value) for value in coords):
            raise ValueError(f"{label_path}:{line_number}: box values must be finite")
        x_center, y_center, width, height = coords
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
            raise ValueError(f"{label_path}:{line_number}: normalized coordinates must be in [0, 1]")
        # A zero-area box cannot train a detector. Drop only that annotation, retain the image,
        # and report the number skipped so this source defect is visible to the user.
        if width == 0 or height == 0:
            skipped_degenerate += 1
            continue
        rows.append(" ".join([str(PROJECT_CLASSES[source_class]), *[f"{v:.6f}" for v in coords]]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(rows) + ("\n" if rows else ""))
    return len(rows), skipped_degenerate


def copy_split(root: Path, aliases: tuple[str, ...], target_split: str, source_names: dict[int, str]):
    found = find_split(root, aliases)
    if not found:
        raise ValueError(f"Could not find image/label split: {', '.join(aliases)} under {root}")
    split, image_dir, label_dir = found
    target_images = STAGING / "images" / target_split
    target_labels = STAGING / "labels" / target_split
    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGES)
    objects = skipped = 0
    for image in images:
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            raise ValueError(f"Missing annotation for {split} image {image.name}: expected {label}")
        shutil.copy2(image, target_images / image.name)
        count, bad = remap_label(label, source_names, target_labels / f"{image.stem}.txt")
        objects += count
        skipped += bad
    if not images:
        raise ValueError(f"Split {split} has no supported images")
    return len(images), objects, skipped


def download_dataset(api_key: str) -> Path:
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise SystemExit("Roboflow SDK missing. Install it with: python3 -m pip install 'roboflow>=1.1,<2.0'") from exc
    project = Roboflow(api_key=api_key).workspace("material-identification").project("garbage-classification-3")
    dataset = project.version(1).download("yolov8", location=str(RAW_DIR))
    return Path(dataset.location)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Download public v1 using ROBOFLOW_API_KEY")
    source.add_argument("--source-dir", type=Path, help="Already-downloaded YOLO export directory")
    args = parser.parse_args()
    if args.download:
        api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("Set ROBOFLOW_API_KEY in your shell first; do not paste the key into source files or chat.")
        source_dir = download_dataset(api_key)
    else:
        source_dir = args.source_dir.expanduser().resolve()

    yaml_path = source_dir / "data.yaml"
    if not yaml_path.is_file():
        raise SystemExit(f"Missing source data.yaml in {source_dir}")
    source_names = load_class_names(yaml_path)
    if {name.lower() for name in source_names.values()} != set(PROJECT_CLASSES):
        raise SystemExit(
            "Source classes do not exactly match this mapping. "
            f"Expected {sorted(PROJECT_CLASSES)}, found {sorted(name.lower() for name in source_names.values())}. "
            "No data was copied; review the class mapping before proceeding."
        )

    if DEST.exists() and any(p.is_file() and p.name != ".gitkeep" for p in DEST.rglob("*")) and not (DEST / ".prepared-by-script").is_file():
        raise SystemExit(f"Destination {DEST} contains files not marked as generated by this script. Move it aside before replacing it.")
    shutil.rmtree(STAGING, ignore_errors=True)
    shutil.rmtree(BACKUP, ignore_errors=True)
    STAGING.mkdir(parents=True)
    try:
        train_images, train_boxes, train_skipped = copy_split(source_dir, ("train",), "train", source_names)
        val_images, val_boxes, val_skipped = copy_split(source_dir, ("valid", "val"), "val", source_names)
        try:
            test_images, test_boxes, test_skipped = copy_split(source_dir, ("test",), "test", source_names)
        except ValueError as exc:
            if "Could not find image/label split" not in str(exc):
                raise
            test_images = test_boxes = test_skipped = 0

        for split in ("train", "val", "test"):
            (STAGING / "images" / split / ".gitkeep").touch()
            (STAGING / "labels" / split / ".gitkeep").touch()
        (STAGING / ".prepared-by-script").write_text("Generated by scripts/prepare_dataset.py\n")
        if DEST.exists():
            DEST.rename(BACKUP)
        try:
            STAGING.rename(DEST)
        except Exception:
            if BACKUP.exists() and not DEST.exists():
                BACKUP.rename(DEST)
            raise
        shutil.rmtree(BACKUP, ignore_errors=True)
    except Exception:
        shutil.rmtree(STAGING, ignore_errors=True)
        raise

    print(f"Prepared YOLO data at {DEST}")
    print(f"Train: {train_images} images, {train_boxes} boxes")
    print(f"Validation: {val_images} images, {val_boxes} boxes")
    print(f"Test (kept separate): {test_images} images, {test_boxes} boxes")
    print(f"Skipped zero-area annotations: {train_skipped + val_skipped + test_skipped}")
    print("Class map: PLASTIC→0, METAL→1, GLASS→2, PAPER→3, CARDBOARD→4, BIODEGRADABLE→5")
    print("Note: Biodegradable is not a general Trash / Other class.")


if __name__ == "__main__":
    main()
