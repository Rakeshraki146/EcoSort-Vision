from contextlib import contextmanager
import random
from pathlib import Path
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def resolved_dataset_yaml(path: str):
    """Give Ultralytics an absolute dataset root, independent of its global settings."""
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = ROOT / source
    source = source.resolve()
    config = yaml.safe_load(source.read_text())
    dataset_root = Path(config.get("path", ".")).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (source.parent / dataset_root).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    config["path"] = str(dataset_root)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="waste-dataset-", delete=False) as temp:
            yaml.safe_dump(config, temp, sort_keys=False)
            temp_path = Path(temp.name)
        yield temp_path
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@contextmanager
def quick_dataset_yaml(path: str, train_per_class: int = 24, val_per_class: int = 6):
    """Create a small deterministic, class-balanced sample for a fast smoke run."""
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = ROOT / source
    source = source.resolve()
    config = yaml.safe_load(source.read_text())
    dataset_root = Path(config.get("path", ".")).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (source.parent / dataset_root).resolve()
    names = config["names"]
    if isinstance(names, list):
        class_ids = list(range(len(names)))
        quick_names = names
    else:
        class_ids = sorted(int(key) for key in names)
        quick_names = {int(key): value for key, value in names.items()}

    temp_path = None
    temp_root = None
    try:
        temp_root = tempfile.TemporaryDirectory(prefix="waste-quick-", dir=ROOT / "data")
        sample_root = Path(temp_root.name)

        def sample_split(split: str, per_class: int):
            image_dir = dataset_root / "images" / split
            label_dir = dataset_root / "labels" / split
            by_class = {class_id: [] for class_id in class_ids}
            for label in sorted(label_dir.glob("*.txt")):
                present = set()
                for row in label.read_text().splitlines():
                    if row.strip():
                        present.add(int(row.split()[0]))
                for class_id in present:
                    if class_id in by_class:
                        image = next((image_dir / f"{label.stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp") if (image_dir / f"{label.stem}{ext}").is_file()), None)
                        if image is not None:
                            by_class[class_id].append((image, label))
            rng = random.Random(42 + (0 if split == "train" else 1))
            selected = {}
            for class_id, items in by_class.items():
                if not items:
                    raise ValueError(f"No labeled examples for class {class_id} in {split}")
                selected.update({image.name: (image, label) for image, label in rng.sample(items, min(per_class, len(items)))})
            out_images = sample_root / "images" / split
            out_labels = sample_root / "labels" / split
            out_images.mkdir(parents=True)
            out_labels.mkdir(parents=True)
            for image, label in selected.values():
                (out_images / image.name).symlink_to(image.resolve())
                (out_labels / label.name).symlink_to(label.resolve())
            return len(selected)

        train_count = sample_split("train", train_per_class)
        val_count = sample_split("val", val_per_class)
        config.update(path=str(sample_root), train="images/train", val="images/val", names=quick_names)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="waste-quick-", delete=False) as temp:
            yaml.safe_dump(config, temp, sort_keys=False)
            temp_path = Path(temp.name)
        yield temp_path, train_count, val_count
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if temp_root is not None:
            temp_root.cleanup()
