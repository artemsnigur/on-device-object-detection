package com.louistrls.yolomini

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector

class MobileNetDetector(
    context: Context,
    private val scoreThreshold: Float = YoloDetector.CONFIDENCE_THRESHOLD,
    private val maxResults: Int = -1
) : FrameDetector {
    companion object {
        const val INPUT_SIZE = 384
    }

    init {
        require(scoreThreshold.isFinite() && scoreThreshold in 0f..1f)
        require(maxResults == -1 || maxResults > 0)
    }

    private val detector = ObjectDetector.createFromOptions(
        context,
        ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setModelAssetPath(DetectionModel.MOBILE_NET.assetName)
                    .setDelegate(Delegate.CPU)
                    .build()
            )
            // Synchronous calls on the camera executor: no extra queue or dropped callbacks.
            .setRunningMode(RunningMode.IMAGE)
            .setScoreThreshold(scoreThreshold)
            .apply { if (maxResults > 0) setMaxResults(maxResults) }
            .build()
    )
    private val scalePaint = Paint(Paint.FILTER_BITMAP_FLAG)


    override fun detect(bitmap: Bitmap): List<DetectionResult> {
        // The training images were stretched. Give MediaPipe a square ARGB image;
        // normalization, label indices (including background) and SSD NMS come from metadata.
        // Use a separate bitmap: closing MPImage recycles the bitmap it wraps.
        val input = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val image = try {
            Canvas(input).drawBitmap(bitmap, null, Rect(0, 0, INPUT_SIZE, INPUT_SIZE), scalePaint)
            BitmapImageBuilder(input).build()
        } catch (error: Exception) {
            input.recycle()
            throw error
        }
        try {
            return detector.detect(image).detections().mapNotNull { detection ->
                val category = detection.categories().maxByOrNull { it.score() }
                    ?: return@mapNotNull null
                // Names are read by MediaPipe from labels.txt; never index YOLO's label list.
                val name = category.categoryName()
                if (name !in pantographLabels) return@mapNotNull null
                val box = detection.boundingBox()
                val frameBox = rescaleBox(
                    Box(box.left, box.top, box.right, box.bottom),
                    INPUT_SIZE, INPUT_SIZE, bitmap.width, bitmap.height
                )
                if (frameBox.area <= 0f) return@mapNotNull null
                DetectionResult(frameBox, name, category.score())
            }.sortedByDescending { it.score }
        } finally {
            image.close()
        }
    }

    override fun close() = detector.close()
}
