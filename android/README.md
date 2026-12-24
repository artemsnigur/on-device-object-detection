# Android parts

Kotlin files written for this study, taken from the benchmark version of the YoloMini app.
They are here to be read: the app they belong to is not part of this repository, so they do
not build on their own.

| File | What it does |
|---|---|
| `ResearchBenchmarkRunner.kt` | Runs the whole experiment on the phone: output checks, predictions, timing blocks, cooling pauses, ZIP export |
| `ResearchMath.kt` | Balanced model order (Williams square) and percentiles |
| `Yolo11Tensor.kt`, `Yolo26Tensor.kt` | Decode the raw model outputs, independent of Android so that they can be unit-tested |
| `VoiceCommand.kt`, `VoiceCommandListener.kt` | Command phrases and the offline recognizer |
| `VoiceRecordingBenchmark.kt`, `VoiceBenchmarkSummary.kt` | Feed test recordings through the recognizer and summarize the result |

The package name `com.louistrls.yolomini` is that of the original app.
