# YoloMini Research, the Android app

The app used for every measurement in this repository. It has three parts:

- **Live detection** with a choice of six models, a four-step inspection checklist and offline voice commands.
- **Model benchmark:** runs all six models on the 78 test images without a computer and exports a ZIP file.
- **Voice benchmark:** feeds recordings, clean and with noise, through the speech recognizer and exports a ZIP file.

It is based on [YoloMini by Louis Treels](https://github.com/louistrls/YOLO-inference-test-app), whose package name
`com.louistrls.yolomini` it keeps.

## Who wrote what

| Part | Author |
|---|---|
| Camera preview, first YOLO detector, overlay, checklist, settings (`MainActivity`, `HomeActivity`, `YoloDetector`, `OverlayView`, `MaintenanceTask`, `ImageUtils`, layouts) | Louis Treels, changed by Artem Snigur |
| Model selection, MobileNet, YOLO11 and YOLO26 detectors and their output decoding | Artem Snigur |
| Both benchmarks and the ZIP export (`Research*`, `VoiceBenchmark*`, `VoiceRecordingBenchmark`) | Artem Snigur |
| Voice commands (`VoiceCommand`, `VoiceCommandListener`) | Artem Snigur |

## Build

JDK 21 and Android SDK 36:

```sh
./gradlew assembleDebug testDebugUnitTest
```

This works without the files below. The app is built for 64-bit ARM phones with Android 7 or newer.

## Files you have to add

They are not in the repository because of their size or their licence. All paths are inside `app/src/main/assets/`.

| File | Where to get it |
|---|---|
| `vosk-model-en-us/` | `./download_vosk_model.sh` |
| `yolo11n_pantograph_float32.tflite`, `yolo26n_pantograph_float32.tflite`, `mobilenet_float32.tflite` | train them: [`training/`](../training/README.md) |
| `yolo26n_pantograph_int8_mixed.tflite`, `yolo26n_pantograph_dynamic_int8.tflite` | [`src/quantize.py`](../src/quantize.py) |
| `best_int8.tflite` | the original model, from Louis Treels' repository |
| `research/images/`, `research/*.bin` | test images of the dataset and a reference output, only for the model benchmark |
| `voice_benchmark/speech/` | recordings made with the macOS command `say`, only for the voice benchmark |

A model that is missing shows an error in the live view; the others still work. The benchmarks compare every file with
the checksums in `protocol.json`, so they accept only the exact files of this study.

The tests in `app/src/androidTest` run on a phone and need the models too.
