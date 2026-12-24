import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluate import average_precision, count_errors, iou  # noqa: E402
from voice import summarize  # noqa: E402

TRUTH = {
    "images": [{"id": 0, "width": 640, "height": 640, "file_name": "a.jpg"}],
    "categories": [{"id": 1, "name": "brush"}, {"id": 2, "name": "connector"}],
    "annotations": [
        {"id": 1, "image_id": 0, "category_id": 1, "bbox": [0, 0, 100, 100], "area": 10000,
         "iscrowd": 0},
        {"id": 2, "image_id": 0, "category_id": 1, "bbox": [300, 300, 100, 100], "area": 10000,
         "iscrowd": 0},
    ],
}


def det(bbox, score, category_id=1):
    return {"image_id": 0, "category_id": category_id, "score": score, "bbox": bbox}


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)
    assert iou([0, 0, 10, 10], [10, 0, 10, 10]) == 0.0


def test_perfect_detections():
    dets = [det([0, 0, 100, 100], 0.9), det([300, 300, 100, 100], 0.8)]
    assert average_precision(TRUTH, dets) == pytest.approx((1.0, 1.0))
    assert count_errors(TRUTH, dets) == (2, 0, 0)


def test_duplicate_is_false_and_other_object_missed():
    dets = [det([0, 0, 100, 100], 0.9), det([2, 2, 100, 100], 0.8)]
    assert count_errors(TRUTH, dets) == (1, 1, 1)


def test_wrong_class_is_false_and_missed():
    dets = [det([0, 0, 100, 100], 0.9, category_id=2), det([300, 300, 100, 100], 0.8)]
    assert count_errors(TRUTH, dets) == (1, 1, 1)


def test_low_scores_do_not_count_at_the_fixed_threshold():
    assert count_errors(TRUTH, [det([0, 0, 100, 100], 0.19)]) == (0, 2, 0)


def test_voice_command_must_be_heard_exactly_once():
    def row(expected, heard):
        return {"condition": "clean", "expected": expected, "heard": heard, "delay_s": ""}

    result = summarize([row("NEXT", "NEXT"), row("NEXT", "NEXT|NEXT"), row("NEXT", "REPEAT"),
                        row("NEXT", ""), row("", "PHOTO"), row("", "")])["clean"]
    assert (result["commands"], result["correct"]) == (4, 1)
    assert (result["non_commands"], result["false_triggers"]) == (2, 1)
