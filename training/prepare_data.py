"""Check the Roboflow COCO export and copy it into the layout a trainer expects.

    python training/prepare_data.py DATASET prepared/yolo --format yolo
    python training/prepare_data.py DATASET prepared/mediapipe --format mediapipe

DATASET is the unpacked COCO export with the folders train, valid and test. The split is kept
as it is and no image or object is dropped. Boxes that reach up to half a pixel past the image
border are clipped, because the trainers reject them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

CLASSES = ["CLEANED BRUSHES", "GROUND CONNECTOR", "PANTOGRAPH BRUSHES",
           "PANTOGRAPH STRUCTURE", "UNCLEANED BRUSHES"]
EXPECTED = {"train": (1545, 4230), "valid": (147, 205), "test": (78, 103)}
MAX_EXCESS = 0.51


def corners(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Turn a COCO box [x, y, width, height] into corners inside the image."""
    x, y, w, h = box
    if not (w > 0 and h > 0):
        raise ValueError(f"empty box: {box}")
    if max(-x, -y, x + w - width, y + h - height) > MAX_EXCESS:
        raise ValueError(f"box outside the image: {box}")
    return max(0, x), max(0, y), min(width, x + w), min(height, y + h)


def yolo_line(annotation: dict, image: dict) -> str:
    """Class number from 0, then centre and size as fractions of the image."""
    width, height = image["width"], image["height"]
    x1, y1, x2, y2 = corners(annotation["bbox"], width, height)
    values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
              (x2 - x1) / width, (y2 - y1) / height)
    return " ".join([str(annotation["category_id"] - 1), *(f"{v:.12f}" for v in values)])


def mediapipe_labels(coco: dict) -> dict:
    """The same COCO document with clipped boxes; Model Maker needs class 0 to be background."""
    images = {image["id"]: image for image in coco["images"]}
    annotations = []
    for annotation in coco["annotations"]:
        image = images[annotation["image_id"]]
        x1, y1, x2, y2 = corners(annotation["bbox"], image["width"], image["height"])
        annotations.append({**annotation, "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "area": (x2 - x1) * (y2 - y1)})
    categories = [{"id": i, "name": name} for i, name in enumerate(["background", *CLASSES])]
    return {**coco, "annotations": annotations, "categories": categories}


def check(coco: dict, split: str) -> None:
    names = {category["id"]: category["name"] for category in coco["categories"]}
    if [names.get(i) for i in range(1, 6)] != CLASSES:
        raise ValueError(f"{split}: unexpected classes {names}")
    if (len(coco["images"]), len(coco["annotations"])) != EXPECTED[split]:
        raise ValueError(f"{split}: this is not version 2 of the dataset")
    if any(annotation["category_id"] not in range(1, 6) for annotation in coco["annotations"]):
        raise ValueError(f"{split}: object of an unknown class")


def prepare(source: Path, target: Path, layout: str) -> None:
    target.mkdir(parents=True)
    seen: dict[str, str] = {}
    for split in EXPECTED:
        coco = json.loads((source / split / "_annotations.coco.json").read_text())
        check(coco, split)
        images = target / ("images/" + split if layout == "yolo" else split + "/images")
        images.mkdir(parents=True)
        for image in coco["images"]:
            photo = source / split / image["file_name"]
            digest = hashlib.sha256(photo.read_bytes()).hexdigest()
            if seen.setdefault(digest, split) != split:
                raise ValueError(f"{photo.name} is also in {seen[digest]}")
            shutil.copyfile(photo, images / image["file_name"])

        if layout == "mediapipe":
            (target / split / "labels.json").write_text(json.dumps(mediapipe_labels(coco)))
        else:
            labels = target / "labels" / split
            labels.mkdir(parents=True)
            lines: dict[int, list[str]] = {image["id"]: [] for image in coco["images"]}
            by_id = {image["id"]: image for image in coco["images"]}
            for annotation in coco["annotations"]:
                image_id = annotation["image_id"]
                lines[image_id].append(yolo_line(annotation, by_id[image_id]))
            for image in coco["images"]:
                text = "".join(line + "\n" for line in lines[image["id"]])
                (labels / image["file_name"]).with_suffix(".txt").write_text(text)
        print(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} objects")

    if layout == "yolo":
        names = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
        (target / "dataset.yaml").write_text(
            f"path: {json.dumps(str(target.resolve()))}\n"
            f"train: images/train\nval: images/valid\ntest: images/test\nnames:\n{names}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--format", choices=("yolo", "mediapipe"), required=True)
    args = parser.parse_args()
    prepare(args.source, args.target, args.format)


if __name__ == "__main__":
    main()
