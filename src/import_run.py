"""Convert a results ZIP exported by the Android benchmark app into compact CSV files.

The archive checksums are verified first. Four files are written per run:

    run.json         device, conditions, models and protocol settings
    predictions.csv  every detection of every model on the 78 test images
    timings.csv      every measured call
    blocks.csv       CPU time, battery temperature and thermal status per timing block

Usage:
    python src/import_run.py YoloMiniResearch_RUN.zip data/runs/galaxy_s22
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path


def read_archive(path: Path) -> dict[str, dict]:
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    for name, digest in json.loads(files["checksums.json"]).items():
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {name}")
    return {name: json.loads(data) for name, data in files.items() if name.endswith(".json")}


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def convert(files: dict[str, dict], out: Path) -> None:
    protocol, device = files["protocol.json"], files["device.json"]
    blocks = [files[f"block_{i}.json"] for i in range(1, protocol["total_blocks"] + 1)]
    out.mkdir(parents=True, exist_ok=True)

    predictions = []
    for model in protocol["models"]:
        for p in files[f"quality_{model['key']}.json"]["predictions"]:
            predictions.append([model["key"], p["image_id"], p["category_id"], p["score"],
                                *p["bbox"]])
    write_csv(out / "predictions.csv",
              ["model", "image_id", "category_id", "score", "x", "y", "width", "height"],
              predictions)

    write_csv(out / "timings.csv",
              ["block", "model", "image_id", "elapsed_ns", "status"],
              [[b["block"], b["model"], r["image_id"], r["elapsed_ns"], r["status"]]
               for b in blocks for r in b["records"]])

    write_csv(out / "blocks.csv",
              ["block", "model", "pass", "position", "wall_ms", "process_cpu_ms",
               "battery_c_before", "battery_c_after", "thermal_before", "thermal_after"],
              [[b["block"], b["model"], b["pass"], b["position"],
                (b["after"]["elapsed_realtime_ns"] - b["before"]["elapsed_realtime_ns"]) / 1e6,
                b["after"]["process_cpu_ms"] - b["before"]["process_cpu_ms"],
                b["before"]["battery_temperature_c"], b["after"]["battery_temperature_c"],
                b["before"]["thermal_status"], b["after"]["thermal_status"]]
               for b in blocks])

    run = {
        "device": f"{device['manufacturer']} {device['model']}",
        "soc": f"{device['soc_manufacturer']} {device['soc_model']}",
        "android": device["android"],
        "display": device["display_mode_selected"],
        "charging": blocks[0]["before"]["plugged"] != 0,
        "power_saving": blocks[0]["before"]["power_save_mode"],
        "litert": device["runtime_artifact"].split(":")[-1],
        "mediapipe": device["mediapipe"],
        "models": [{k: m[k] for k in ("key", "label", "sha256", "bytes", "input_size",
                                      "threads_policy", "postprocessing")}
                   for m in protocol["models"]],
        "protocol": {k: protocol[k] for k in (
            "image_count", "object_count", "passes_per_model", "warmup_calls_per_block",
            "total_measured_calls", "schedule", "quality_score_floor", "quality_max_results",
            "timing_score_threshold", "fixed_iou_threshold", "timing", "timing_excludes",
            "thermal_policy", "ground_truth_sha256")},
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(read_archive(args.archive), args.output)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
