import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from prepare_data import mediapipe_labels, yolo_line  # noqa: E402

IMAGE = {"id": 7, "file_name": "a.jpg", "width": 640, "height": 640}


def annotation(box, category=3):
    return {"id": 1, "image_id": 7, "category_id": category, "bbox": box}


def test_yolo_line_has_class_from_zero_and_centre_and_size_as_fractions():
    values = yolo_line(annotation([160, 320, 320, 64]), IMAGE).split()
    assert values[0] == "2"
    assert [float(v) for v in values[1:]] == [0.5, 0.55, 0.5, 0.1]


def test_box_half_a_pixel_outside_is_clipped():
    coco = {"images": [IMAGE], "annotations": [annotation([-0.5, 600, 100.5, 40.5])],
            "categories": []}
    result = mediapipe_labels(coco)
    assert result["annotations"][0]["bbox"] == [0, 600, 100, 40]
    assert result["annotations"][0]["area"] == 4000
    assert result["categories"][0] == {"id": 0, "name": "background"}
    assert result["categories"][3]["name"] == "PANTOGRAPH BRUSHES"


@pytest.mark.parametrize("box", [[-2, 0, 50, 50], [600, 0, 50, 50], [10, 10, 0, 5]])
def test_wrong_box_is_an_error(box):
    with pytest.raises(ValueError):
        yolo_line(annotation(box), IMAGE)
