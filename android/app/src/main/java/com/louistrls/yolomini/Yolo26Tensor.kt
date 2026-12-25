package com.louistrls.yolomini

import java.nio.ByteBuffer

// The exported head already supplies pixel-space xyxy, probabilities and final class IDs.
// Keep this independent of Android so layout, clipping and NMS-free decoding are testable.
internal fun writeYolo26Input(pixels: IntArray, destination: ByteBuffer) {
    require(destination.capacity() == pixels.size * 3 * Float.SIZE_BYTES)
    destination.clear()
    for (shift in intArrayOf(16, 8, 0)) {
        for (pixel in pixels) destination.putFloat(((pixel shr shift) and 255) / 255f)
    }
    destination.rewind()
}

internal fun decodeYolo26Output(
    output: FloatArray,
    frameWidth: Int,
    frameHeight: Int,
    scoreThreshold: Float,
    maxResults: Int
): List<DetectionResult> {
    require(output.size % 6 == 0 && frameWidth > 0 && frameHeight > 0)
    require(scoreThreshold.isFinite() && scoreThreshold in 0f..1f && maxResults > 0)
    val results = ArrayList<DetectionResult>()
    for (offset in output.indices step 6) {
        val score = output[offset + 4]
        if (!score.isFinite() || score < scoreThreshold || score > 1f) continue
        val rawClass = output[offset + 5]
        if (!rawClass.isFinite()) continue
        val classId = rawClass.toInt()
        if (classId !in pantographLabels.indices || rawClass != classId.toFloat()) continue
        val left = output[offset]
        val top = output[offset + 1]
        val right = output[offset + 2]
        val bottom = output[offset + 3]
        if (!left.isFinite() || !top.isFinite() || !right.isFinite() || !bottom.isFinite()) continue
        val box = rescaleBox(Box(left, top, right, bottom), 640, 640, frameWidth, frameHeight)
        if (box.area > 0f) results.add(DetectionResult(box, pantographLabels[classId], score))
    }
    // No sigmoid, SSD decoding or additional NMS. Limit only after score ordering.
    return results.sortedByDescending { it.score }.take(maxResults)
}
