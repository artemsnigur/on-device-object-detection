package com.louistrls.yolomini

import kotlin.math.max
import kotlin.math.min

// Box math lives here, in plain Kotlin without Android classes (like RectF),
// so it can be checked by normal unit tests (DetectionTest.kt).

// A rectangle in pixels
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val width get() = right - left
    val height get() = bottom - top
    val area get() = max(0f, width) * max(0f, height)
}

// Data structure to store YOLO detection results
data class DetectionResult(
    val boundingBox: Box,
    val className: String,
    val score: Float
)

// Step 1 of placing a box: model output -> camera frame pixels.
// YOLO gives the box center and size as fractions (0..1) of the input image.
// The input is the whole frame stretched to a square, so x is multiplied by the frame width
// and y by the frame height. The box is then clamped so it stays inside the frame.
fun normalizedToPixels(cx: Float, cy: Float, w: Float, h: Float, frameWidth: Int, frameHeight: Int): Box = Box(
    left = ((cx - w / 2) * frameWidth).coerceIn(0f, frameWidth.toFloat()),
    top = ((cy - h / 2) * frameHeight).coerceIn(0f, frameHeight.toFloat()),
    right = ((cx + w / 2) * frameWidth).coerceIn(0f, frameWidth.toFloat()),
    bottom = ((cy + h / 2) * frameHeight).coerceIn(0f, frameHeight.toFloat())
)

// MediaPipe returns pixel boxes in its square input; restore the original frame shape.
fun rescaleBox(box: Box, sourceWidth: Int, sourceHeight: Int, frameWidth: Int, frameHeight: Int): Box = Box(
    (box.left * frameWidth / sourceWidth).coerceIn(0f, frameWidth.toFloat()),
    (box.top * frameHeight / sourceHeight).coerceIn(0f, frameHeight.toFloat()),
    (box.right * frameWidth / sourceWidth).coerceIn(0f, frameWidth.toFloat()),
    (box.bottom * frameHeight / sourceHeight).coerceIn(0f, frameHeight.toFloat())
)

// Step 2 of placing a box: camera frame pixels -> screen pixels.
// The camera preview (PreviewView, FILL_CENTER mode) enlarges the frame until it covers the whole
// screen and centers it, so the parts that do not fit are cut off. We move the boxes the same way.
fun mapFillCenter(box: Box, frameWidth: Int, frameHeight: Int, viewWidth: Int, viewHeight: Int): Box {
    // Zoom factor: the bigger of the two, so that the frame covers the screen in both directions
    val scale = max(viewWidth.toFloat() / frameWidth, viewHeight.toFloat() / frameHeight)
    // Shift caused by the part of the frame that is cut off on each side (0 or negative)
    val offsetX = (viewWidth - frameWidth * scale) / 2f
    val offsetY = (viewHeight - frameHeight * scale) / 2f
    return Box(
        left = box.left * scale + offsetX,
        top = box.top * scale + offsetY,
        right = box.right * scale + offsetX,
        bottom = box.bottom * scale + offsetY
    )
}

// Intersection over Union: overlap area / combined area. 1 = same box, 0 = no overlap.
fun calculateIoU(box1: Box, box2: Box): Float {
    val intersection = Box(
        left = max(box1.left, box2.left),
        top = max(box1.top, box2.top),
        right = min(box1.right, box2.right),
        bottom = min(box1.bottom, box2.bottom)
    )
    if (intersection.width <= 0f || intersection.height <= 0f) return 0f

    val union = box1.area + box2.area - intersection.area
    return intersection.area / union
}

// Non-Maximum Suppression: YOLO returns many almost identical boxes for one object, we keep the best one.
// It is done separately for each class: a "PANTOGRAPH BRUSHES" box must not remove
// a "CLEANED BRUSHES" box on the same brushes. The result is sorted by descending score.
fun applyNMS(boxes: List<DetectionResult>, iouThreshold: Float): List<DetectionResult> {
    val selectedBoxes = mutableListOf<DetectionResult>()

    for ((_, classBoxes) in boxes.groupBy { it.className }) {
        val sortedBoxes = classBoxes.sortedByDescending { it.score }.toMutableList()
        while (sortedBoxes.isNotEmpty()) {
            // Keep the best remaining box and delete the ones that overlap it too much
            val bestBox = sortedBoxes.removeAt(0)
            selectedBoxes.add(bestBox)
            sortedBoxes.removeAll { calculateIoU(bestBox.boundingBox, it.boundingBox) > iouThreshold }
        }
    }
    return selectedBoxes.sortedByDescending { it.score }
}
