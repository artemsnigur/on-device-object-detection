package com.louistrls.yolomini

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class Yolo26TensorTest {
    @Test fun inputUsesThreeRgbPlanesWithUnitNormalization() {
        val buffer = ByteBuffer.allocateDirect(24).order(ByteOrder.nativeOrder())
        writeYolo26Input(intArrayOf(0xff804020.toInt(), 0xff00ff80.toInt()), buffer)
        val actual = FloatArray(6)
        buffer.asFloatBuffer().get(actual)
        assertArrayEquals(floatArrayOf(128/255f, 0f, 64/255f, 1f, 32/255f, 128/255f), actual, 0f)
    }

    @Test fun pixelBoxesRestoreNonSquareFramesAndClipAtTheFrameBoundary() {
        val raw = floatArrayOf(-20f, 160f, 660f, 480f, .9f, 3f)
        for ((width, height) in listOf(1280 to 720, 720 to 1280, 640 to 640)) {
            val result = decodeYolo26Output(raw, width, height, .2f, 100).single()
            assertEquals(Box(0f, height/4f, width.toFloat(), height*3/4f), result.boundingBox)
            assertEquals("PANTOGRAPH STRUCTURE", result.className)
            assertEquals(.9f, result.score, 0f)
        }
    }

    @Test fun overlappingRowsSurviveWithoutNmsAndLimitsUseTheHighestScores() {
        val raw = floatArrayOf(
            10f, 10f, 100f, 100f, .2f, 2f,
            11f, 11f, 101f, 101f, .9f, 2f,
            12f, 12f, 102f, 102f, .8f, 4f
        )
        assertEquals(3, decodeYolo26Output(raw, 640, 640, .2f, 100).size)
        assertEquals(listOf(.9f, .8f), decodeYolo26Output(raw, 640, 640, .001f, 2).map { it.score })
    }

    @Test fun emptyNonFiniteAndInvalidClassRowsAreRejected() {
        val raw = floatArrayOf(
            -20f, 0f, -1f, 30f, .9f, 0f,
            30f, 0f, 20f, 30f, .9f, 0f,
            Float.NaN, 0f, 20f, 30f, .9f, 0f,
            0f, 0f, 20f, 30f, Float.POSITIVE_INFINITY, 0f,
            0f, 0f, 20f, 30f, .9f, 5f,
            0f, 0f, 20f, 30f, .9f, 1.5f,
            0f, 0f, 20f, 30f, .199f, 0f
        )
        assertTrue(decodeYolo26Output(raw, 640, 640, .2f, 100).isEmpty())
    }
}
