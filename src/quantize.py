"""Post-training INT8 quantization of the exported YOLO26n model. No retraining.

Three recipes:

    mixed        INT8 weights and activations for convolutions and fully connected layers,
                 everything else in Float32. This is the model recommended in the README.
    static-all   INT8 for every supported operation. Kept to show the failure: box corners
                 (0-640), scores (0-1) and class numbers end up in one INT8 tensor with one
                 scale, about 2.8, so every score is rounded to zero.
    dynamic      INT8 weights, Float32 activations. Needs no calibration images.

Usage (Python 3.12, `pip install ai-edge-quantizer==0.10.0 ai-edge-litert==2.3.0 pillow`):
    python src/quantize.py yolo26n_float32.tflite out.tflite --recipe mixed --data DATASET

DATASET is the Roboflow COCO export; only its `train` images are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

CALIBRATION_IMAGES = 300
MIN_PER_CLASS = 20


def choose_calibration_images(coco: dict) -> list[str]:
    """A fixed, label-aware sample: up to 20 images of each class, rarest first, then fill.

    The order comes from a hash of the file name, so the choice does not depend on the file
    system, and no validation or test image can be selected.
    """
    classes = defaultdict(set)
    for ann in coco["annotations"]:
        classes[ann["image_id"]].add(ann["category_id"])
    present = set().union(*classes.values())
    ranked = sorted(coco["images"], key=lambda im: hashlib.sha256(
        f"YOLO26n-int8:42:{im['file_name']}".encode()).hexdigest())

    chosen = set()
    rarest_first = sorted(sorted(present),
                          key=lambda c: sum(c in classes[im["id"]] for im in ranked))
    for category in rarest_first:
        chosen.update([im["id"] for im in ranked if category in classes[im["id"]]][:MIN_PER_CLASS])
    for im in ranked:
        if len(chosen) >= CALIBRATION_IMAGES:
            break
        chosen.add(im["id"])
    return [im["file_name"] for im in ranked if im["id"] in chosen]


def load_image(path: Path):
    """640x640 RGB image as a Float32 tensor of shape [1, 3, 640, 640] in 0..1."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class CalibrationSet:
    """The quantizer may iterate over the samples more than once."""

    def __init__(self, folder: Path, names: list[str], input_name: str):
        self.folder, self.names, self.input_name = folder, names, input_name

    def __iter__(self):
        for name in self.names:
            yield {self.input_name: load_image(self.folder / name)}


def quantize(source: Path, target: Path, recipe_name: str, data: Path | None) -> None:
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_quantizer import qtyping, quantizer, recipe

    ops = qtyping.TFLOperationName
    model = quantizer.Quantizer(str(source))
    if recipe_name == "dynamic":
        model.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    elif recipe_name == "static-all":
        model.load_quantization_recipe(recipe.static_wi8_ai8())
        for op in (ops.INPUT, ops.OUTPUT):
            model.update_quantization_recipe(regex=".*", operation_name=op,
                                             algorithm_key=recipe.AlgorithmName.NO_QUANTIZE)
    else:
        for op in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D, ops.FULLY_CONNECTED):
            model.add_static_config(regex=".*", operation_name=op,
                                    activation_num_bits=8, weight_num_bits=8)

    calibration = None
    if model.need_calibration:
        if data is None:
            raise SystemExit(f"--data is required for the {recipe_name} recipe")
        folder = data / "train"
        names = choose_calibration_images(
            json.loads((folder / "_annotations.coco.json").read_text()))
        [(signature, tensors)] = Interpreter(str(source)).get_signature_list().items()
        print(f"calibrating on {len(names)} training images")
        calibration = model.calibrate(
            {signature: CalibrationSet(folder, names, tensors["inputs"][0])}, num_threads=4)

    model.quantize(calibration_result=calibration,
                   enable_progress_bar=False).export_model(str(target))
    print(f"{source.stat().st_size / 2**20:.2f} MiB -> {target.stat().st_size / 2**20:.2f} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--recipe", choices=("mixed", "static-all", "dynamic"), default="mixed")
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    quantize(args.source, args.target, args.recipe, args.data)


if __name__ == "__main__":
    main()
