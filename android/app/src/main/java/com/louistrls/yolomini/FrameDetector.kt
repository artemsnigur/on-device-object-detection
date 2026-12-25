package com.louistrls.yolomini

import android.graphics.Bitmap

enum class DetectionModel(val displayName: String, val assetName: String) {
    YOLO("YOLO INT8 (640x640, CPU)", "best_int8.tflite"),
    MOBILE_NET("MobileNet Float32 (384x384, CPU)", "mobilenet_float32.tflite"),
    YOLO26N("YOLO26n FP32 (640x640, CPU)", "yolo26n_pantograph_float32.tflite"),
    YOLO11N("YOLO11n FP32 (640x640, CPU)", "yolo11n_pantograph_float32.tflite"),
    YOLO26N_INT8_MIXED("YOLO26n INT8 mixed (640x640, CPU)", "yolo26n_pantograph_int8_mixed.tflite"),
    YOLO26N_DYNAMIC("YOLO26n dynamic INT8 (640x640, CPU)", "yolo26n_pantograph_dynamic_int8.tflite")
}

val pantographLabels = listOf(
    "CLEANED BRUSHES", "GROUND CONNECTOR", "PANTOGRAPH BRUSHES",
    "PANTOGRAPH STRUCTURE", "UNCLEANED BRUSHES"
)

// Create, detect and close on the camera executor. The caller owns the input bitmap.
// Results always use upright camera-frame pixels, before the preview's center crop.
interface FrameDetector : AutoCloseable {
    fun detect(bitmap: Bitmap): List<DetectionResult>
}

// Only the camera executor accesses this session; switching cannot race with inference.
class DetectorSession(private val factory: (DetectionModel) -> FrameDetector) : AutoCloseable {
    var model: DetectionModel? = null
        private set
    private var detector: FrameDetector? = null
    private var closed = false

    fun select(model: DetectionModel) {
        check(!closed) { "Detector session is closed" }
        if (this.model == model) return
        // Keep the working detector if creating its replacement fails.
        val replacement = factory(model)
        val previous = detector
        detector = replacement
        this.model = model
        previous?.close()
    }

    fun detect(bitmap: Bitmap): List<DetectionResult> {
        check(!closed) { "Detector session is closed" }
        return checkNotNull(detector) { "No model is loaded" }.detect(bitmap)
    }

    override fun close() {
        if (closed) return
        closed = true
        val previous = detector
        detector = null
        model = null
        previous?.close()
    }
}
