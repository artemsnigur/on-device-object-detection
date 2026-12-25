package com.louistrls.yolomini

import android.content.Context
import android.graphics.Bitmap

/** PTQ W8A8 weighted operators, mixed graph, Float32 external I/O; no external NMS. */
class Yolo26Int8MixedDetector(
    context: Context,
    scoreThreshold: Float = YoloDetector.CONFIDENCE_THRESHOLD,
    maxResults: Int = Int.MAX_VALUE
) : FrameDetector {
    // The validated Float32 input/output contract and frame restoration are identical to FP32 YOLO26n.
    internal val core = Yolo26Detector(context, scoreThreshold, maxResults, DetectionModel.YOLO26N_INT8_MIXED.assetName)
    override fun detect(bitmap: Bitmap) = core.detect(bitmap)
    override fun close() = core.close()
}
