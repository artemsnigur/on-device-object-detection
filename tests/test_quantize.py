import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quantize import CALIBRATION_IMAGES, choose_calibration_images  # noqa: E402


def dataset(count):
    """`count` images of a common class; every 100th image also shows a rare class."""
    images = [{"id": i, "file_name": f"{i:04}.jpg"} for i in range(count)]
    annotations = [{"image_id": i, "category_id": 1} for i in range(count)]
    annotations += [{"image_id": i, "category_id": 2} for i in range(0, count, 100)]
    return {"images": images, "annotations": annotations}


def test_calibration_set_has_the_right_size_and_covers_rare_classes():
    names = choose_calibration_images(dataset(1500))
    assert len(names) == len(set(names)) == CALIBRATION_IMAGES
    assert {f"{i:04}.jpg" for i in range(0, 1500, 100)} <= set(names)


def test_calibration_set_does_not_depend_on_file_order():
    coco = dataset(1500)
    shuffled = {**coco, "images": coco["images"][::-1]}
    assert choose_calibration_images(coco) == choose_calibration_images(shuffled)
