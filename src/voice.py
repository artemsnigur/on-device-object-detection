"""Voice-command benchmark: import the app's results ZIP and recompute the tables.

Usage:
    python src/voice.py                                     # print tables, write results/voice.csv
    python src/voice.py --check                             # fail if they differ from the file
    python src/voice.py --import RUN.zip data/voice/NAME    # convert a new archive
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
from pathlib import Path

from import_run import read_archive, write_csv

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = {"clean": "Quiet", "white_snr10": "White noise, 10 dB",
              "white_snr0": "White noise, 0 dB", "babble_snr5": "Background talk, 5 dB"}


def convert(archive: Path, out: Path) -> None:
    files = read_archive(archive)
    device = files["device.json"]
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in files["recordings.json"]["results"]:
        heard = [e for e in r["events"] if e["command"]]
        delay = ""
        if len(heard) == 1 and heard[0]["command"] == r["expected"] and heard[0]["kind"] == "result":
            delay = round(heard[0]["audio_pos_s"] - r["speech_end_s"], 3)
        rows.append([r["condition"], r["voice"], r["text"], r["expected"] or "",
                     "|".join(e["command"] for e in heard), delay,
                     round(r["compute_ms"], 3), r["audio_s"]])
    write_csv(out / "recordings.csv",
              ["condition", "voice", "text", "expected", "heard", "delay_s", "compute_ms",
               "audio_s"], rows)

    write_csv(out / "detection_blocks.csv",
              ["block", "voice_commands", "seconds", "frames", "processing_ms_median",
               "process_cpu_ms", "thermal_before", "thermal_after", "power_saving"],
              [[b["block"], "on" if b["voice"] else "off", b["seconds"], b["frames"],
                b["processing_ms_median"],
                b["after"]["process_cpu_ms"] - b["before"]["process_cpu_ms"],
                b["before"]["thermal_status"], b["after"]["thermal_status"],
                b["before"]["power_save_mode"]]
               for b in files["detection.json"]["blocks"]])

    (out / "run.json").write_text(json.dumps({
        "device": f"{device['manufacturer']} {device['model']}",
        "android": device["android"],
        "display": device["display_mode_selected"],
    }, indent=2) + "\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(recordings: list[dict[str, str]]) -> dict[str, dict]:
    """A command is correct only if exactly the expected command was heard, once."""
    summary = {}
    for condition in CONDITIONS:
        rows = [r for r in recordings if r["condition"] == condition]
        commands = [r for r in rows if r["expected"]]
        others = [r for r in rows if not r["expected"]]
        delays = [float(r["delay_s"]) for r in commands if r["delay_s"]]
        summary[condition] = {
            "commands": len(commands),
            "correct": sum(r["heard"] == r["expected"] for r in commands),
            "non_commands": len(others),
            "false_triggers": sum(bool(r["heard"]) for r in others),
            "median_delay_s": f"{statistics.median(delays):.2f}" if delays else "",
        }
    return summary


def detection_rate(blocks: list[dict[str, str]], state: str) -> tuple[float, float]:
    """Frames per second and CPU use (100% = one core) with voice commands on or off."""
    chosen = [b for b in blocks if b["voice_commands"] == state]
    seconds = sum(float(b["seconds"]) for b in chosen)
    return (sum(int(b["frames"]) for b in chosen) / seconds,
            sum(float(b["process_cpu_ms"]) for b in chosen) / seconds / 10)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--import", dest="source", nargs=2, type=Path, metavar=("ZIP", "OUT"))
    args = parser.parse_args()
    if args.source:
        convert(*args.source)
        print("wrote", args.source[1])
        return 0

    rows = []
    for run_dir in sorted(p for p in (ROOT / "data" / "voice").iterdir() if p.is_dir()):
        print(f"\n{run_dir.name}")
        for condition, s in summarize(read_csv(run_dir / "recordings.csv")).items():
            rows.append({"run": run_dir.name, "condition": condition, **s})
            print(f"  {CONDITIONS[condition]:<24}{s['correct']:>4} of {s['commands']} correct"
                  f"{s['false_triggers']:>5} of {s['non_commands']} false triggers")
        blocks = read_csv(run_dir / "detection_blocks.csv")
        for state in ("off", "on"):
            fps, cpu = detection_rate(blocks, state)
            print(f"  voice {state:<4}{fps:>6.2f} FPS{cpu:>7.1f}% CPU")

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = ROOT / "results" / "voice.csv"
    if args.check:
        same = out.read_text() == buffer.getvalue()
        print("\nresults/voice.csv:", "matches" if same else "DIFFERS")
        return 0 if same else 1
    out.write_text(buffer.getvalue())
    print("\nwrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
