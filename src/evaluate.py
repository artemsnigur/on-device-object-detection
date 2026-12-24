"""Recompute detection quality and processing time from the raw phone data.

Quality: COCO AP over the 78 test images (at most 100 detections per image), plus correct,
missed and false detections at score >= 0.20 and IoU >= 0.50 with the same class.
Time: median, mean and 95th percentile of all measured calls per model.

Usage:
    python src/evaluate.py            # print the tables and write results/*.csv
    python src/evaluate.py --check    # also fail if they differ from the committed files
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("poco_f6_pro", "galaxy_s22", "galaxy_s22_bt40")
SCORE, IOU = 0.20, 0.50


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_predictions(run_dir: Path) -> dict[str, list[dict]]:
    models: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv(run_dir / "predictions.csv"):
        models[row["model"]].append({
            "image_id": int(row["image_id"]), "category_id": int(row["category_id"]),
            "score": float(row["score"]),
            "bbox": [float(row[k]) for k in ("x", "y", "width", "height")]})
    return models


def average_precision(truth: dict, detections: list[dict]) -> tuple[float, float]:
    """AP50 and AP50:95. Classes without ground truth are left out of the mean, as in COCO."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = json.loads(json.dumps(truth))
        coco.createIndex()
        run = COCOeval(coco, coco.loadRes(json.loads(json.dumps(detections))), "bbox")
        run.evaluate()
        run.accumulate()
        run.summarize()
    return float(run.stats[1]), float(run.stats[0])


def iou(a: list[float], b: list[float]) -> float:
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def count_errors(truth: dict, detections: list[dict]) -> tuple[int, int, int]:
    """Correct, missed and false detections: greedy matching, highest score first."""
    objects = defaultdict(list)
    for ann in truth["annotations"]:
        objects[ann["image_id"], ann["category_id"]].append(ann["bbox"])
    total = sum(map(len, objects.values()))

    correct = false = 0
    for det in sorted((d for d in detections if d["score"] >= SCORE),
                      key=lambda d: -d["score"]):
        free = objects[det["image_id"], det["category_id"]]
        best = max(free, key=lambda box: iou(det["bbox"], box), default=None)
        if best is not None and iou(det["bbox"], best) >= IOU:
            free.remove(best)
            correct += 1
        else:
            false += 1
    return correct, total - correct, false


def timing(run_dir: Path) -> dict[str, np.ndarray]:
    times: dict[str, list[float]] = defaultdict(list)
    for row in read_csv(run_dir / "timings.csv"):
        if row["status"] != "ok":
            raise ValueError(f"failed call in {run_dir.name}, block {row['block']}")
        times[row["model"]].append(int(row["elapsed_ns"]) / 1e6)
    return {model: np.array(values) for model, values in times.items()}


def evaluate_run(name: str, truth: dict) -> list[dict]:
    run_dir = ROOT / "data" / "runs" / name
    run = json.loads((run_dir / "run.json").read_text())
    predictions, times = load_predictions(run_dir), timing(run_dir)
    rows = []
    for model in run["models"]:
        key = model["key"]
        ap50, ap = average_precision(truth, predictions[key])
        correct, missed, false = count_errors(truth, predictions[key])
        ms = times[key]
        rows.append({
            "run": name, "model": model["label"],
            "AP50": f"{100 * ap50:.2f}", "AP50_95": f"{100 * ap:.2f}",
            "correct": correct, "missed": missed, "false": false,
            "precision": f"{100 * correct / (correct + false):.2f}",
            "recall": f"{100 * correct / (correct + missed):.2f}",
            "calls": len(ms), "median_ms": f"{np.median(ms):.2f}",
            "mean_ms": f"{ms.mean():.2f}", "p95_ms": f"{np.percentile(ms, 95):.2f}",
            "size_MiB": f"{model['bytes'] / 2**20:.2f}"})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    truth_bytes = (ROOT / "data" / "ground_truth.json").read_bytes()
    truth = json.loads(truth_bytes)
    rows = []
    for name in RUNS:
        run = json.loads((ROOT / "data" / "runs" / name / "run.json").read_text())
        if hashlib.sha256(truth_bytes).hexdigest() != run["protocol"]["ground_truth_sha256"]:
            raise ValueError(f"{name} was recorded with different ground truth")
        rows += evaluate_run(name, truth)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    columns = ("AP50", "AP50_95", "missed", "false", "median_ms", "p95_ms", "size_MiB")
    for name in RUNS:
        print(f"\n{name}\n{'model':<22}" + "".join(f"{c:>11}" for c in columns))
        for row in rows:
            if row["run"] == name:
                print(f"{row['model']:<22}" + "".join(f"{row[c]:>11}" for c in columns))

    out = ROOT / "results" / "comparison.csv"
    if args.check:
        same = out.read_text() == buffer.getvalue()
        print("\nresults/comparison.csv:", "matches" if same else "DIFFERS")
        return 0 if same else 1
    out.write_text(buffer.getvalue())
    print("\nwrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
