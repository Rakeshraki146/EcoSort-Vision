# EcoSort Vision

EcoSort Vision is a small web application for detecting and classifying **each waste object independently** in an uploaded image. It uses an Ultralytics YOLO object detector and returns one bounding box, class, and confidence score per detected item. The browser shows the annotated image, individual detections, total count, and counts by class.

## Current model and data status

The source dataset has been downloaded and prepared locally. A quick demo checkpoint is present at `models/best.pt`, trained for one epoch on 144 training images and checked on 36 validation images. Its recall was 0.034 and mAP@0.5 was 0.0206, so it is only a pipeline smoke model and is not reliable for sorting. Full training and representative evaluation have not been run. The UI and API report missing weights explicitly if the checkpoint is absent; they do not synthesize output.

The application uses these exact class names and IDs:

| ID | Class |
|---:|---|
| 0 | Plastic |
| 1 | Metal |
| 2 | Glass |
| 3 | Paper |
| 4 | Cardboard |
| 5 | Biodegradable |

The selected public detector dataset supports five material classes plus `BIODEGRADABLE`. It does **not** provide a general `Trash / Other` class, so the project uses the accurate name `Biodegradable` rather than pretending those labels are equivalent. A future general residual-trash class needs separately annotated examples.

## Requirements and start

Python 3.10 or newer is recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Interactive API documentation is at <http://127.0.0.1:8000/docs>. If `models/best.pt` is absent, upload controls remain usable, but Detect will explain that weights are needed. Ultralytics may download its small pretrained base checkpoint when training is started; installation/runtime may require network access.

## Configuration

Set values in `.env` (or environment variables):

- `MODEL_PATH=models/best.pt`: trained Ultralytics detection checkpoint (`.pt`). Absolute paths are also accepted.
- `CONFIDENCE_THRESHOLD=0.35`: default minimum confidence; the interface can set a per-request value from 0.10 to 0.90.
- `MAX_UPLOAD_MB=12`: maximum upload size.
- `IMAGE_SIZE=960`: inference image size used by Ultralytics. Boxes returned by the model are in original image pixel coordinates.

Only JPG, PNG, and WEBP uploads are accepted. Files are decoded and checked for corruption, byte size, and a 25 megapixel limit, held in memory for inference, and not saved by the application. The annotated preview is returned as a JPEG data URL.

## Dataset preparation

The selected source is [GARBAGE CLASSIFICATION 3, version 1](https://universe.roboflow.com/material-identification/garbage-classification-3), published by Material Identification under CC BY 4.0. It contains object-detection boxes in YOLO format. The source class order is `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`; [scripts/prepare_dataset.py](scripts/prepare_dataset.py) checks the source class names, remaps every box by its name, and copies the train, validation, and optional test splits into the project layout. Its exact mapping is:

| Source name | Project ID | Project name |
|---|---:|---|
| PLASTIC | 0 | Plastic |
| METAL | 1 | Metal |
| GLASS | 2 | Glass |
| PAPER | 3 | Paper |
| CARDBOARD | 4 | Cardboard |
| BIODEGRADABLE | 5 | Biodegradable |

To download with your own Roboflow key, set it in the shell (do not commit it or paste it into source files), then run:

```bash
export ROBOFLOW_API_KEY='your Roboflow private API key'
python3 scripts/prepare_dataset.py --download
```

Alternatively, download a YOLOv8 export of version 1 from Roboflow and pass its extracted folder:

```bash
python3 scripts/prepare_dataset.py --source-dir /path/to/GARBAGE-CLASSIFICATION-3-1
```

The script rejects unexpected or extra classes rather than silently dropping them. It skips only zero-area boxes (27 in the downloaded source) and reports the skipped count; all remaining labels are checked for valid normalized coordinates. Prepared data is stored as below; the test split is preserved separately and is not used by training or validation. Current prepared counts: 14,225 training images, 2,098 validation images, and 1,042 test images. The supplied test split contains no Glass boxes, so it is not a complete six-class test set.

```text
data/waste/
├── images/
│   ├── train/   # training JPG/PNG/WEBP images
│   └── val/     # validation images
└── labels/
    ├── train/   # one .txt per image
    └── val/
```

Each label file has one object per line in standard YOLO normalized `class_id x_center y_center width height` format. Coordinates and dimensions are normalized to [0, 1] relative to image width and height. For example, `0 0.52 0.48 0.20 0.35` denotes a Plastic box. Class IDs must match the table above. Images containing multiple items have multiple annotation lines. Empty label files are appropriate for images with no target objects. Ensure the split contains representative examples and avoid putting near-duplicate images in both training and validation.

The script requires Python package `roboflow` for authenticated downloads; it is listed in `requirements.txt`. Review the dataset terms and provide CC BY 4.0 attribution when redistributing derived data. A whole-image classification dataset (one label per image) is not sufficient: object detection needs a box annotation for every target object.

## Train, validate, and infer

With the virtual environment activated and annotated data in place:

```bash
# Fine-tune an Ultralytics pretrained detector; outputs are under runs/waste/detector/
python scripts/train.py --weights yolo11n.pt --data configs/waste.yaml --epochs 100 --imgsz 960 --batch 8

# Evaluate the selected checkpoint on the configured validation split
python scripts/evaluate.py --weights runs/waste/detector/weights/best.pt --data configs/waste.yaml

# Copy the chosen trained checkpoint into the app's default location
cp runs/waste/detector/weights/best.pt models/best.pt

# Run inference through the web interface or call the API:
curl -F 'file=@path/to/image.jpg' 'http://127.0.0.1:8000/api/detect?confidence=0.35'
```

### Quick demo model

The full run above is slow on a CPU. For a fast end-to-end smoke model, stop any current full training run with Ctrl+C, then run:

```bash
python3 scripts/train.py --quick --weights /Users/tanishqsolanki/Downloads/yolo11n.pt
cp runs/waste/quick-demo/weights/best.pt models/best.pt
```

Quick mode trains for one epoch at 320 px on a deterministic, class-balanced sample of up to 144 training and 36 validation images. It is intended to confirm the training-to-app pipeline and produce a demo checkpoint; **it is not a reliable detector and its validation metrics must not be presented as project performance**. For a dependable model, use the full dataset and a GPU, then evaluate on a representative held-out split.

The training script supports `--device cpu`, `--device 0` for a compatible CUDA device, and `--device mps` where supported. Adjust batch size and image size for available memory. Keep project class names/order consistent when training. The evaluate command reports precision, recall, mAP@0.5, and mAP@0.5:0.95 from Ultralytics validation metrics; these values should be reported only after evaluation has actually completed. Training results are not a guarantee of reliable real-world sorting; inspect per-class metrics and predictions on held-out images.

## API

`GET /api/health` reports whether the configured checkpoint file exists and returns the effective default threshold and upload limit.

`POST /api/detect?confidence=0.35` accepts multipart form field `file` and returns:

```json
{
  "detections": [{"category": "Plastic", "confidence": 0.91, "box": [42.0, 25.0, 210.0, 390.0]}],
  "counts": {"Plastic": 1},
  "total": 1,
  "image": "data:image/jpeg;base64,...",
  "width": 640,
  "height": 480,
  "confidence_threshold": 0.35,
  "message": ""
}
```

The example above documents the response shape; it is illustrative and is **not** an output or performance claim. When there are no detections above threshold, `detections` is empty, `counts` is empty, `total` is zero, and `message` is `No items confidently detected`. Missing weights return HTTP 503 with code `model_missing`; invalid files and oversized uploads return 4xx errors.

## Manual verification checklist

After adding trained weights and starting the app:

1. Upload a labeled test image with multiple waste categories; check distinct boxes, item entries, and class counts.
2. Upload a background/no-target image; confirm “No items confidently detected.”
3. Try an unsupported file and a corrupt image; confirm clear errors.
4. Adjust confidence upward and downward; verify only model detections above the selected threshold are listed.
5. Temporarily point `MODEL_PATH` at a nonexistent file; confirm the UI explains that weights are missing and the API returns a model-missing response.

## Limitations

The project uses the source's `Biodegradable` class rather than `Trash / Other`; it cannot claim general residual-trash detection. The prepared data still needs to be used to train a checkpoint before real detections work. A generic pretrained checkpoint is not treated as a waste detector and is not used as a fallback. Detection quality depends on dataset coverage, annotation quality, and validation. Current inference runs synchronously in the web worker and is intended as a local/demo app rather than a hardened multi-user deployment.
