# New YOLO Models, Quantization and Phone Comparison

Artem Snigur

Research period 22 to 27 October 2026 · Consolidated 1 November 2026

I trained two newer lightweight detectors, YOLO26n and YOLO11n, on the pantograph dataset, added them to the application and compared them with the original YOLO and MobileNet. To reduce the phone processing time of YOLO26n, I then created two INT8 versions of it without retraining: static INT8 mixed and dynamic INT8. Finally, I compared all six models on two phones, including a run with BT-40 glasses connected.

Both new models found all 103 test objects and raised test AP50:95 from 70.96% for the original YOLO to 87.68% for YOLO26n and 86.36% for YOLO11n, but they were slower on the phone. INT8 mixed reduced the median processing time of YOLO26n by about 43% and its size from 9.41 to 2.85 MiB, at a cost of 1.97 percentage points of test AP50:95. In the six-model comparison, it was only 4–8% slower than the original YOLO, and every model gave the same quality on both phones.

## 1 Training

I used the same Roboflow dataset and split as in the MobileNet comparison: 1,545 training, 147 validation and 78 test images. The pretrained nano models were fine-tuned for 30 epochs with batch size 8, 640 × 640 input and seed 42, using Ultralytics 8.4.188. YOLO26n was trained in Google Colab on a Tesla T4 in 17.7 minutes. Because Colab GPU access became limited, YOLO11n was trained on a Windows computer with an RTX 4060 Ti in 14.2 minutes.

As for MobileNet, the model after the final epoch was used. On validation, Ultralytics reported AP50 98.54% and AP50:95 86.45% for YOLO26n, and 98.60% and 86.30% for YOLO11n. Both models were exported to Float32 TFLite, and their outputs were checked against the PyTorch models before they were added to the application.

## 2 Detection quality

The new detectors were added next to the original YOLO and MobileNet. YOLO26n returns final boxes directly, while YOLO11n needs duplicate removal (NMS) within each class at IoU 0.45. All four models were evaluated with the same protocol as in the [previous report](1-mobilenet-and-yolo.md): the Android detectors processed every image in the emulator, Python scored the saved predictions, and correct, false and missed detections were counted at confidence of at least 0.20 and IoU of at least 0.50. All settings were fixed before the test split was evaluated.

| Model | Validation AP50:95 % | Test AP50 % | Test AP50:95 % | False | Missed | Precision % | Recall % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original YOLO INT8 | 76.21 | 97.06 | 70.96 | 7 | 4 | 93.40 | 96.12 |
| MobileNet FP32 | 72.17 | 94.59 | 73.60 | 4 | 7 | 96.00 | 93.20 |
| YOLO26n FP32 | 88.24 | 100.00 | 87.68 | 7 | 0 | 93.64 | 100.00 |
| YOLO11n FP32 | 86.37 | 100.00 | 86.36 | 2 | 0 | 98.10 | 100.00 |

YOLO26n had the highest AP50:95, and YOLO11n made the fewest false detections. The largest gain was for dirty brushes: test AP50:95 of 88.26% for YOLO26n and 83.56% for YOLO11n, against 67.46% for the original YOLO and 51.82% for MobileNet. Each new model produced one false pantograph structure detection on test, where this class has no objects.

## 3 Processing time of the four models

I measured all four models in one session on a POCO F6 Pro with Android 16, using a non-debuggable build and CPU execution. Each model processed the same 78 images four times, giving 312 measured calls per model, in a balanced order with warm-up calls excluded. As before, the timer covered an already decoded image through to the final detections.

| Model | Median ms | Mean ms | p95 ms | Size MiB |
|---|---:|---:|---:|---:|
| Original YOLO INT8 | 77.03 | 79.02 | 93.35 | 3.20 |
| MobileNet FP32 | 100.90 | 101.50 | 118.35 | 12.42 |
| YOLO26n FP32 | 137.21 | 140.73 | 167.02 | 9.41 |
| YOLO11n FP32 | 156.36 | 155.88 | 171.10 | 10.20 |

The original YOLO remained the fastest. The new models took about 1.8 and 2.0 times as long, which motivated quantizing YOLO26n.

## 4 Quantization of YOLO26n

The trained YOLO26n file was quantized on a computer without further training. The default static INT8 recipe reduced all confidence scores to zero, because the final output layer stored box coordinates, scores and class IDs together in one INT8 tensor; that file was rejected. The working static recipe, called mixed below, used INT8 weights and activations for all 102 weighted layers but kept output decoding in Float32. It was calibrated on 300 training images. Dynamic INT8 used INT8 weights with Float32 activations and needed no calibration. Both versions keep Float32 input and output.

The dynamic version produced slightly different outputs on Android than on the computer: on the check image, the phone returned an extra detection. The difference depended on the runtime and its CPU acceleration settings, and its cause was not found. For this reason, the quality of all three versions was measured directly on the phone:

| YOLO26n version | Validation AP50:95 % | Test AP50 % | Test AP50:95 % | False | Missed | Size MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 88.24 | 100.00 | 87.68 | 7 | 0 | 9.41 |
| INT8 mixed | 84.01 | 99.89 | 85.71 | 6 | 1 | 2.85 |
| Dynamic INT8 | 87.74 | 99.96 | 86.37 | 4 | 1 | 2.69 |

Both INT8 versions missed one test object and remained close to FP32 in quality. Dynamic kept more AP50:95, and mixed lost more but was faster, as shown below.

## 5 Processing time of the quantized versions

In a final session on the POCO, each YOLO26n version processed the 78 test images six times, giving 468 measured calls per version in a balanced order.

| YOLO26n version | Median ms | Mean ms | p95 ms |
|---|---:|---:|---:|
| FP32 | 127.59 | 127.06 | 131.60 |
| INT8 mixed | 73.21 | 76.61 | 99.84 |
| Dynamic INT8 | 99.61 | 97.20 | 105.92 |

Mixed reduced the median time by 42.6% and dynamic by 21.9%. An earlier session comparing only FP32 and mixed gave almost the same result, 127.42 against 72.97 ms. Android reported no thermal throttling at block boundaries, and battery temperature stayed between 31 and 33 °C. Absolute times from sections 3, 5 and 6 come from different sessions and builds and are not compared across sections.

## 6 Comparison of all six models on two phones

To compare all six models under the same conditions and on more than one phone, I built a separate research version of the application that runs the complete comparison and exports the results as a ZIP file without a computer. In each run, every model processes the 78 test images six times in a balanced order, giving 468 measured calls per model. It was run on the POCO and twice on a participant's Samsung Galaxy S22: with only the phone screen and with Epson Moverio BT-40 glasses connected.

| Run | Display | Power saving | Charging | Battery °C | Android thermal status |
|---|---|---|---|---:|---|
| POCO F6 Pro | Phone only | Off | Yes | 27–31 | No throttling |
| Galaxy S22 | Phone only | On | Yes | 33–36 | No throttling |
| Galaxy S22 + BT-40 | Phone and glasses | On | No | 37–38 | Light, moderate once |

The BT-40 run started about 13 minutes after the phone-only run began, so the phone had little time to cool, and after block 23 the application paused for about 100 seconds until it cooled. All three runs completed without errors. For every model, the quality computed from each phone's own predictions matched sections 2 and 4, except that the original YOLO scored 70.70% test AP50:95 against 70.96%; the cause of this small difference was not investigated.

| Model | POCO median ms | S22 median ms | S22 + BT-40 median ms | S22 + BT-40 p95 ms |
|---|---:|---:|---:|---:|
| Original YOLO INT8 | 92.49 | 87.29 | 102.69 | 153.48 |
| MobileNet FP32 | 117.57 | 144.67 | 122.84 | 176.56 |
| YOLO11n FP32 | 213.39 | 178.62 | 209.32 | 230.10 |
| YOLO26n FP32 | 187.27 | 156.40 | 186.49 | 216.90 |
| YOLO26n INT8 mixed | 98.56 | 91.16 | 110.75 | 139.76 |
| YOLO26n dynamic INT8 | 110.90 | 108.44 | 130.98 | 216.97 |

In all three runs, the original YOLO was the fastest, followed by INT8 mixed, which was 6.6%, 4.4% and 7.8% slower; YOLO11n FP32 was the slowest. Compared with YOLO26n FP32, INT8 mixed reduced the median time by 47.4%, 41.7% and 40.6%. With the BT-40 connected, the medians of the YOLO models were 17–22% higher than in the phone-only S22 run and the times varied much more, while MobileNet was faster. Because the phone was also warmer and not charging, this shows the combined effect of these conditions rather than the cost of the glasses alone.

## 7 Conclusions

On this dataset, the new YOLO models clearly improved detection quality but were about twice as slow as the original model. INT8 mixed was the best option when speed matters: it made YOLO26n about 1.7 times faster and 3.3 times smaller with a small loss of AP50:95, and in the six-model comparison it gave about 15 percentage points more test AP50:95 than the original YOLO at almost the same processing time. Dynamic INT8 was the smallest and kept more quality, but it was slower and its Android outputs differed from the computer reference. The quality of every model was the same on both phones and with the BT-40 connected.

The limitations are the same as in the previous report: the source videos are shared across splits, the test split was evaluated repeatedly, it has no structure objects, and the model families differ in input size, precision and post-processing. The phone runs also differed in power saving, charging and temperature. The next steps are to repeat the S22 runs with power saving off, the phone charging and a cooling break in between to isolate the effect of the BT-40, record new videos covering all five classes, test live camera use and investigate the dynamic INT8 differences.
