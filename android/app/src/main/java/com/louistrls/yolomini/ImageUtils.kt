package com.louistrls.yolomini

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy

object ImageUtils {

    // Converts a camera frame to a bitmap rotated the same way as the preview on screen.
    // The frame keeps its real size: YoloDetector needs it to place the boxes correctly.
    fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        val bitmap = imageProxy.toBitmap()
        if (imageProxy.imageInfo.rotationDegrees == 0) return bitmap
        val matrix = Matrix()
        matrix.postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())

        return try {
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        } finally {
            bitmap.recycle()
        }
    }
}
