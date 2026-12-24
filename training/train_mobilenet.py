"""Fine-tune MobileNet with MediaPipe Model Maker and export it to Float32 TFLite.

    python training/train_mobilenet.py --data prepared/mediapipe --output runs/mobilenet

The detector is MOBILENET_MULTI_AVG_I384, the one used by Malta et al. Model Maker needs
x86-64 Linux with Python 3.11 and the versions in requirements-mobilenet.txt. No
quantization-aware training is applied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BATCH_SIZE, LEARNING_RATE, SEED = 8, 0.3, 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True,
                        help="output of prepare_data.py --format mediapipe")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    import tensorflow as tf
    from mediapipe_model_maker import object_detector

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(SEED)

    class Detector(object_detector.ObjectDetector):
        """Model Maker has no argument for callbacks, so the log is attached here."""

        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            self._callbacks = [tf.keras.callbacks.CSVLogger(str(args.output / "training.csv"))]

    def load(split: str):
        return object_detector.Dataset.from_coco_folder(
            str(args.data / split), cache_dir=str(args.data / "cache" / split))

    train, valid = load("train"), load("valid")
    model = Detector.create(
        train_data=train, validation_data=valid,
        options=object_detector.ObjectDetectorOptions(
            supported_model=object_detector.SupportedModels.MOBILENET_MULTI_AVG_I384,
            hparams=object_detector.HParams(
                export_dir=str(args.output), epochs=args.epochs,
                batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE)))

    _, metrics = model.evaluate(valid, batch_size=BATCH_SIZE)
    (args.output / "metrics.json").write_text(
        json.dumps({key: float(value) for key, value in metrics.items()}, indent=2))
    model.export_model(model_name="mobilenet_float32.tflite")


if __name__ == "__main__":
    main()
