# Pantograph detection on phones and AR glasses

Which object detector should an augmented-reality maintenance assistant run on the
technician's own phone? This repository compares six detectors of railway pantograph parts on
two Android phones, one of them also with Epson Moverio BT-40 glasses. It covers the whole
way: training, quantization, the Android app that runs and measures the models, the raw data
from the phones, and the code that turns the data into every table below.

This work is part of my research at [RCM2+](https://rcm2pt.org), a research centre in Coimbra, Portugal.

![Detection quality against processing time for six models on two phones](docs/figures/speed_quality.png)

**Result:** YOLO26n quantized to mixed INT8 is the best trade-off. It scores 15 points more
AP50:95 than the original model at almost the same speed, and it is 1.7 to 1.9 times faster
and 3.3 times smaller than its own FP32 version.

| Model | AP50:95 % | Missed | False | POCO F6 Pro, ms | Galaxy S22, ms | S22 + BT-40, ms | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original YOLO INT8 | 70.70 | 4 | 7 | 92.5 | 87.3 | 102.7 | 3.20 |
| MobileNet FP32 | 73.60 | 7 | 4 | 117.6 | 144.7 | 122.8 | 12.42 |
| YOLO11n FP32 | 86.36 | 0 | 2 | 213.4 | 178.6 | 209.3 | 10.20 |
| YOLO26n FP32 | 87.68 | 0 | 7 | 187.3 | 156.4 | 186.5 | 9.41 |
| **YOLO26n INT8 mixed** | **85.71** | **1** | **6** | **98.6** | **91.2** | **110.7** | **2.85** |
| YOLO26n dynamic INT8 | 86.37 | 1 | 4 | 110.9 | 108.4 | 131.0 | 2.69 |

78 test images with 103 objects; median of 468 timed calls per model and phone. All three runs
produced identical detections, so quality is listed once.

## What was done

- **Training.** MobileNet, YOLO11n and YOLO26n were fine-tuned on the pantograph dataset for
  30 epochs and exported to TFLite: [`training/`](training/README.md).
- **Quantization.** The default static INT8 recipe set every YOLO26n score to zero, because
  boxes, scores and class numbers shared one INT8 output tensor. Quantizing only the
  convolutions and fully connected layers fixed it: [`src/quantize.py`](src/quantize.py).
- **Measurement on the phone.** A benchmark mode in the Android app runs all six models without
  a computer: output checks first, then 36 timing blocks in a balanced order (each model takes
  every position once), warm-up calls excluded, pauses when the phone gets hot. The results
  leave the phone as a ZIP file with checksums.
- **Voice commands.** Offline control of the inspection checklist, for work with both hands
  busy. All 130 test commands were recognized in quiet and 126 to 127 with white noise at
  10 dB, but only 18 to 19 over background talk. Detection speed did not drop.

Reports: [MobileNet and YOLO](docs/1-mobilenet-and-yolo.md) ·
[new YOLO models, quantization and phones](docs/2-new-yolo-quantization-phones.md) ·
[voice commands](docs/3-voice-commands.md)

## Limits

- The test images come from the same six videos as the training images. The scores compare the
  models with each other; they do not predict quality on a new train.
- The test set was used several times and has no object of one class, the pantograph structure.
- The phone runs differed in charging, power saving and temperature, so the BT-40 column does
  not isolate the cost of the glasses.
- The voice test used synthetic voices and noise, not technicians in a depot.
- Two of the voice runs on the Galaxy S22 were made with power saving on and the phone
  overheating. Their speech results are valid, their detection speed is not used.

## Reproduce

```sh
pip install -r requirements.txt
python src/evaluate.py   # quality and speed tables, from the raw predictions and timings
python src/voice.py      # voice-command tables
python src/plots.py      # the figure
pytest
```

It takes a few seconds and needs no phone, model or images. With `--check`, the first two
scripts fail if the result differs from the files in `results/`; the CI does this on every push.

## Contents

```
data/runs/        three phone runs: every detection, every timed call, conditions per block
data/voice/       five voice runs: what was said and what was heard for 1,240 recordings each
data/ground_truth.json   boxes of the 78 test images (COCO format)
results/          tables written by the scripts
training/         data preparation, training scripts and logs of the three runs
src/              quantization, evaluation, import of the app's ZIP files, figure
tests/            tests of the evaluation, quantization and data preparation
android/          the app: live detection, model and voice benchmarks (Kotlin)
docs/             reports
```

The trained models and the photographs are not included; [`training/`](training/README.md)
explains how to get the dataset and train again. Run on the original FP32 model and
dataset, `src/quantize.py` gives the two INT8 models measured here, byte for byte, except for a
small `metadata.json` that was attached to the end of the originals.

## Credits

- The app in `android/` is based on YoloMini by
  [Louis Treels](https://github.com/louistrls/YOLO-inference-test-app), who also trained the original YOLO model.
  [`android/README.md`](android/README.md) lists who wrote which part.
- The pantograph detection task and the earlier MobileNet detector come from A. Malta,
  M. Mendes, T. Farinha and A. J. Marques Cardoso, "Augmented reality maintenance assistant
  using MobileNet for object recognition", *Results in Engineering* 30 (2026) 111139,
  [doi:10.1016/j.rineng.2026.111139](https://doi.org/10.1016/j.rineng.2026.111139).
- The boxes in `data/ground_truth.json` are from the Roboflow dataset
  [My First Project, version 2](https://universe.roboflow.com/a-mdkk4/my-first-project-qlwxc),
  licensed CC BY 4.0. They were clipped to the image borders.
- Training: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and
  [MediaPipe Model Maker](https://ai.google.dev/edge/mediapipe/solutions/model_maker).
- Speech recognition: [Vosk](https://alphacephei.com/vosk/).

## License

[MIT](LICENSE) for the code and the measurements, CC BY 4.0 for `data/ground_truth.json`.
The parts of `android/` that come from YoloMini belong to Louis Treels and are published here with permission;
the MIT licence does not cover them.
