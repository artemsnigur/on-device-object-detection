package com.louistrls.yolomini

import org.junit.Assert.assertEquals
import org.junit.Test

class DetectionTest {

    private val eps = 1e-3f

    @Test
    fun mediaPipePixelBox_restoresNonSquareCameraFrame() {
        assertBox(
            Box(192f, 108f, 768f, 432f),
            rescaleBox(Box(76.8f, 76.8f, 307.2f, 307.2f), 384, 384, 960, 540)
        )
    }

    @Test
    fun mediaPipePixelBox_clampsToPortraitFrame() {
        assertBox(
            Box(0f, 0f, 480f, 1080f),
            rescaleBox(Box(-10f, -20f, 400f, 410f), 384, 384, 480, 1080)
        )
    }

    private fun assertBox(expected: Box, actual: Box) {
        assertEquals(expected.left, actual.left, eps)
        assertEquals(expected.top, actual.top, eps)
        assertEquals(expected.right, actual.right, eps)
        assertEquals(expected.bottom, actual.bottom, eps)
    }

    @Test
    fun normalizedToPixels_scalesAxesByFrameSize() {
        // A 1080x1920 portrait frame stretched to the square input: x uses the width, y the height
        val box = normalizedToPixels(cx = 0.5f, cy = 0.25f, w = 0.2f, h = 0.1f, frameWidth = 1080, frameHeight = 1920)
        assertBox(Box(432f, 384f, 648f, 576f), box)
    }

    @Test
    fun normalizedToPixels_boxOutsideFrame_isClamped() {
        val box = normalizedToPixels(cx = 0.05f, cy = 0.98f, w = 0.2f, h = 0.1f, frameWidth = 1000, frameHeight = 500)
        assertBox(Box(0f, 465f, 150f, 500f), box)
    }

    @Test
    fun fillCenter_tallScreen_cropsSidesOfFrame() {
        // 480x640 frame on a 1080x2340 screen: scaled by 2340/640 and centered, sides overflow
        val scale = 2340f / 640f
        val offsetX = (1080f - 480f * scale) / 2f
        val mapped = mapFillCenter(Box(0f, 0f, 480f, 640f), 480, 640, 1080, 2340)
        assertBox(Box(offsetX, 0f, 1080f - offsetX, 2340f), mapped)

        // The frame center stays at the screen center
        val center = mapFillCenter(Box(240f, 320f, 240f, 320f), 480, 640, 1080, 2340)
        assertEquals(540f, center.left, eps)
        assertEquals(1170f, center.top, eps)
    }

    @Test
    fun iou_values() {
        val a = Box(0f, 0f, 10f, 10f)
        assertEquals(1f, calculateIoU(a, a), eps)
        assertEquals(0f, calculateIoU(a, Box(20f, 20f, 30f, 30f)), eps)
        assertEquals(0f, calculateIoU(a, Box(10f, 0f, 20f, 10f)), eps) // touching edges
        assertEquals(25f / 175f, calculateIoU(a, Box(5f, 5f, 15f, 15f)), eps)
    }

    @Test
    fun nms_removesSameClassDuplicates() {
        val best = DetectionResult(Box(0f, 0f, 10f, 10f), "GROUND CONNECTOR", 0.9f)
        val duplicate = DetectionResult(Box(1f, 1f, 10f, 10f), "GROUND CONNECTOR", 0.8f)
        val separate = DetectionResult(Box(50f, 50f, 60f, 60f), "GROUND CONNECTOR", 0.75f)
        assertEquals(listOf(best, separate), applyNMS(listOf(duplicate, separate, best), 0.45f))
    }

    @Test
    fun nms_keepsOverlappingBoxesOfDifferentClasses() {
        // Same physical brushes, seen as two classes: both must survive for the checklist steps
        val brushes = DetectionResult(Box(0f, 0f, 10f, 10f), "PANTOGRAPH BRUSHES", 0.8f)
        val cleaned = DetectionResult(Box(0f, 0f, 10f, 10f), "CLEANED BRUSHES", 0.9f)
        assertEquals(listOf(cleaned, brushes), applyNMS(listOf(brushes, cleaned), 0.45f))
    }
}
