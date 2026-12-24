"""Fine-tune YOLO26n or YOLO11n on the pantograph dataset and export it to Float32 TFLite.

    python training/train_yolo.py yolo26n --data prepared/yolo --output runs/yolo26n
    python training/train_yolo.py yolo26n --output runs/yolo26n --export-only

The export runs on the CPU and needs Linux or macOS. YOLO11n was trained on Windows and
exported on another computer; `--train-only` and `--export-only` allow the same.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SETTINGS = {"batch": 8, "imgsz": 640, "seed": 42, "patience": 0}  # patience 0: no early stop
# YOLO26n gives final boxes by itself. With YOLO11n duplicates are removed at IoU 0.45, as in
# the Android app.
DUPLICATES = {"yolo26n": {"nms": False}, "yolo11n": {"iou": 0.45}}


def train(name: str, data: Path, output: Path, epochs: int, device: str, workers: int,
          fraction: float) -> None:
    from ultralytics import YOLO

    config = str(data.resolve() / "dataset.yaml")
    YOLO(f"{name}.pt").train(data=config, epochs=epochs, device=device, workers=workers,
                             fraction=fraction, project=str(output.resolve()), name="fit",
                             **SETTINGS, **({"nms": False} if name == "yolo26n" else {}))
    # The model after the last epoch is used, as for MobileNet; best.pt is not.
    metrics = YOLO(last_checkpoint(output)).val(
        data=config, split="val", imgsz=640, batch=8, device=device, workers=workers,
        conf=0.001, max_det=100, rect=False, project=str(output.resolve()), name="validation",
        save_json=True,  # also scores with the COCO rules; without it the numbers are higher
        **DUPLICATES[name])
    (output / "metrics.json").write_text(json.dumps(
        {key: float(value) for key, value in metrics.results_dict.items()}, indent=2))


def last_checkpoint(output: Path) -> Path:
    return output.resolve() / "fit" / "weights" / "last.pt"


def export(name: str, output: Path) -> None:
    """One 640x640 image in, raw predictions out. The Android code decodes them."""
    from ultralytics import YOLO

    exported = Path(YOLO(last_checkpoint(output)).export(
        format="litert", imgsz=640, batch=1, device="cpu", nms=False))
    target = output / f"{name}_float32.tflite"
    shutil.copyfile(exported, target)
    print(f"{target}: {target.stat().st_size / 2**20:.2f} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=("yolo26n", "yolo11n"))
    parser.add_argument("--data", type=Path, help="output of prepare_data.py --format yolo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="0", help="GPU number, or cpu")
    parser.add_argument("--workers", type=int, default=2, help="use 0 on Windows")
    parser.add_argument("--fraction", type=float, default=1.0, help="part of the training images")
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--train-only", action="store_true")
    steps.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    if not args.export_only:
        if args.data is None:
            parser.error("--data is required for training")
        args.output.mkdir(parents=True)
        train(args.model, args.data, args.output, args.epochs, args.device, args.workers,
              args.fraction)
    if not args.train_only:
        export(args.model, args.output)


if __name__ == "__main__":
    main()
