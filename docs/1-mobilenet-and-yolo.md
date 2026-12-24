# MobileNet and YOLO Comparison

Artem Snigur

Research period 14 to 21 October 2026 · Consolidated 1 November 2026

After receiving access to the labelled pantograph dataset, I trained a MobileNet detector for the five component classes, added it to YoloMini next to the existing YOLO model, and compared the two on the same images and on a POCO F6 Pro phone.

On the 78-image test split, YOLO missed fewer objects, 4 against 7, and had higher AP50. MobileNet produced fewer false detections, 4 against 7, and had higher AP50:95, 73.60% against 70.96%. YOLO was faster on the phone in both sessions. Neither model was better on every metric.

## 1 Dataset

I used version 2 of the shared Roboflow pantograph project and kept its existing split: 1,545 training images with 4,230 objects, 147 validation images with 205 objects and 78 test images with 103 objects. The images come from 740 source frames; each training frame was exported in three augmented variants.

| Class | Training objects | Validation objects | Test objects |
|---|---:|---:|---:|
| CLEANED BRUSHES | 638 | 19 | 11 |
| GROUND CONNECTOR | 459 | 22 | 13 |
| PANTOGRAPH BRUSHES | 1,884 | 110 | 54 |
| PANTOGRAPH STRUCTURE | 85 | 5 | 0 |
| UNCLEANED BRUSHES | 1,164 | 49 | 25 |

The classes are imbalanced. The pantograph structure has only five validation objects and none in test. No image or source frame appears in more than one split, but the same six source videos occur in all three, so the test split does not represent independent recordings.

## 2 MobileNet training

I fine-tuned the pretrained MOBILENET_MULTI_AVG_I384 detector, the specification used by Malta et al. [1], with MediaPipe Model Maker in Google Colab on a Tesla T4. Training used 30 epochs, batch size 8, 384 × 384 input, the Model Maker learning-rate parameter 0.3 and seed 42. The model was exported as a 12.42 MiB Float32 TFLite file; QAT was not applied. Data preparation and training took about 32 minutes.

![Training and validation total loss across 30 epochs](figures/training_loss.png)

Training loss fell from 4.1950 to 0.1287 and validation loss from 1.1812 to 0.3211. The lowest validation loss, 0.3089, was at epoch 28; the final epoch 30 was exported. On the validation set, Model Maker reported AP50 97.88%, AP50:95 76.73% and AP75 90.97%. The paper reported 94.59% AP50 and 79.70% AP50:95, but this run used five classes instead of four and different object counts, so it is not an exact reproduction.

## 3 Android evaluation

I added MobileNet to YoloMini through MediaPipe Tasks Vision, with CPU execution and a model selector, and kept the original YOLO model. The two pipelines differ in more than architecture. YOLO uses 640 × 640 input, an INT8-labelled export with Float32 input and output, and NMS within each class at IoU 0.45. MobileNet uses 384 × 384 Float32 input and MediaPipe's NMS across classes at IoU 0.30. The comparison therefore covers the two deployed detectors as a whole.

The Android detectors themselves processed every validation and test image in the emulator, and Python scored the saved predictions. AP followed the COCO method, with up to 100 detections per image. Correct, false and missed detections were counted at confidence of at least 0.20 and IoU of at least 0.50 with the same class. All settings were fixed before the test split was evaluated.

## 4 Detection quality

| Split | Model | AP50 % | AP50:95 % | False | Missed | Precision % | Recall % |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | YOLO INT8 | 95.95 | 76.21 | 13 | 13 | 93.66 | 93.66 |
| Validation | MobileNet FP32 | 98.63 | 72.17 | 8 | 7 | 96.12 | 96.59 |
| Test | YOLO INT8 | 97.06 | 70.96 | 7 | 4 | 93.40 | 96.12 |
| Test | MobileNet FP32 | 94.59 | 73.60 | 4 | 7 | 96.00 | 93.20 |

On validation, MobileNet made fewer errors and had higher AP50:95 in four of the five classes. YOLO's higher overall AP50:95 came from the pantograph structure class, which has only five objects. Because test has no structure objects, its AP averages four classes, so validation and test values should not be compared with each other.

| Test class | Objects | YOLO AP50:95 % | MobileNet AP50:95 % | YOLO missed | MobileNet missed |
|---|---:|---:|---:|---:|---:|
| CLEANED BRUSHES | 11 | 59.68 | 82.19 | 0 | 0 |
| GROUND CONNECTOR | 13 | 87.04 | 80.71 | 0 | 0 |
| PANTOGRAPH BRUSHES | 54 | 69.68 | 79.66 | 2 | 0 |
| UNCLEANED BRUSHES | 25 | 67.46 | 51.82 | 2 | 7 |

All seven MobileNet misses on test were dirty brushes. In four cases, the box was correct but the confidence was between 0.11 and 0.18, below the 0.20 threshold. In three cases, the confidence was high but the box was too large, with IoU between 0.25 and 0.50; one of them had IoU 0.4988. The seven frames came from two short intervals of one video.

## 5 Processing time on the phone

I measured both detectors on a POCO F6 Pro with Android 16, using a separate non-debuggable build and CPU execution. In each of two sessions, every model processed the same 78 images three times, giving 234 measured calls per model; ten warm-up calls before each block were excluded. The timer covered an already decoded image through to the final detections, without camera capture, model loading or drawing.

| Session | Model | Median ms | Mean ms | p95 ms |
|---|---|---:|---:|---:|
| 1 | YOLO INT8 | 69.73 | 68.27 | 74.32 |
| 1 | MobileNet FP32 | 83.93 | 83.58 | 90.93 |
| 2 | YOLO INT8 | 70.39 | 69.42 | 74.26 |
| 2 | MobileNet FP32 | 109.74 | 108.55 | 122.92 |

YOLO was faster in both sessions. Its time hardly changed between them, while MobileNet's median rose by 31% in the second session; the cause was not found. In the second session, where temperatures were recorded, Android reported no thermal throttling at block boundaries. Memory use and energy were not measured, and these times are not camera frame rates.

## 6 Conclusions

The original YOLO was smaller, 3.20 MiB against 12.42 MiB, faster on the phone and missed fewer test objects. MobileNet produced fewer false detections and higher test AP50:95. The better choice depends on which errors matter more for inspection.

The main limitations are the shared source videos across splits, the unknown training split of the original YOLO, the absence of structure objects in test and the differences between the two pipelines. The results do not show that one architecture is better in general.

The next steps were to record separate videos covering all five classes, run longer live-camera tests on the phone, investigate the timing difference between sessions, and compare newer lightweight YOLO models. The new YOLO models are covered in the [next report](2-new-yolo-quantization-phones.md).

## Reference

[1] A. Malta, M. Mendes, T. Farinha and A. J. Marques Cardoso. Augmented reality maintenance assistant using MobileNet for object recognition. Results in Engineering 30 (2026), 111139. https://doi.org/10.1016/j.rineng.2026.111139
