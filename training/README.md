# Training

Three detectors were fine-tuned on the same dataset, with the same split, for 30 epochs with
batch size 8 and seed 42. The model after the last epoch is the one that was measured on the
phones.

| Model | Input | Trained on | Time | Validation AP50 % | Validation AP50:95 % | Log |
|---|---|---|---:|---:|---:|---|
| MobileNet MultiHW-AVG | 384 × 384 | Colab, Tesla T4 | 32 min | 97.88 | 76.73 | [csv](runs/mobilenet.csv) |
| YOLO26n | 640 × 640 | Colab, Tesla T4 | 18 min | 98.54 | 86.45 | [csv](runs/yolo26n.csv) |
| YOLO11n | 640 × 640 | Windows PC, RTX 4060 Ti | 14 min | 98.60 | 86.30 | [csv](runs/yolo11n.csv) |

The MobileNet time includes data preparation. The scores come from two tools, Model Maker and
Ultralytics, so use them to follow the training; the comparison between models is the one on
the test images in the [main README](../README.md). The AP columns inside the YOLO logs are
higher than in this table, because Ultralytics does not use the COCO rules while it trains.

## Run it

Download [version 2 of the dataset](https://universe.roboflow.com/a-mdkk4/my-first-project-qlwxc)
from Roboflow in COCO format and unpack it into `DATASET`.

```sh
# YOLO: Python 3.12, a GPU for training
pip install -r training/requirements-yolo.txt
python training/prepare_data.py DATASET prepared/yolo --format yolo
python training/train_yolo.py yolo26n --data prepared/yolo --output runs/yolo26n
python training/train_yolo.py yolo11n --data prepared/yolo --output runs/yolo11n
python src/quantize.py runs/yolo26n/yolo26n_float32.tflite yolo26n_int8.tflite \
    --recipe mixed --data DATASET

# MobileNet: Python 3.11 on x86-64 Linux, for example Colab
pip install -r training/requirements-mobilenet.txt
python training/prepare_data.py DATASET prepared/mediapipe --format mediapipe
python training/train_mobilenet.py --data prepared/mediapipe --output runs/mobilenet
```

To try the YOLO script without a GPU, add `--device cpu --epochs 1 --fraction 0.02`.

## How close this is to the original runs

The models were trained in notebooks; these scripts are a shorter version with the same
settings. Checked against the saved models and data:

- The prepared images and YOLO labels are identical to the original ones; the MobileNet boxes
  differ only by floating-point rounding.
- Scoring the two trained YOLO models again gives the values in the table (YOLO11n: 86.31).
- Exporting them again gives TFLite files with exactly the same output on 20 images.

The full training was not repeated, and the shorter MobileNet script has not been run.
