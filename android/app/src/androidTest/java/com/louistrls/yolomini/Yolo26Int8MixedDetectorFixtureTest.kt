package com.louistrls.yolomini

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt

/** Independently test Bitmap -> NCHW -> real Android runtime -> clipped frame detections. */
@RunWith(AndroidJUnit4::class)
class Yolo26Int8MixedDetectorFixtureTest {
    @Test fun bitmapPipelineMatchesTheTrainedBinaryFixture() {
        val directory = InstrumentationRegistry.getArguments().getString("yolo26MixedFixtureInput")
        assumeTrue("Supply the trained fixture directory in app-private files", directory != null)
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val input = File(context.filesDir, requireNotNull(directory))
        val contract = JSONObject(File(input, "contract.json").readText())
        val values = FloatArray(3 * 640 * 640)
        ByteBuffer.wrap(File(input, "input_rgb_f32.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values)
        val plane = 640 * 640
        val pixels = IntArray(plane) { i ->
            (255 shl 24) or ((values[i]*255).roundToInt() shl 16) or
                ((values[plane+i]*255).roundToInt() shl 8) or (values[2*plane+i]*255).roundToInt()
        }
        val frame = Bitmap.createBitmap(pixels, 640, 640, Bitmap.Config.ARGB_8888)
        try {
            Yolo26Int8MixedDetector(context).use { detector ->
                val expected = contract.getJSONArray("reference_predictions")
                repeat(3) {
                    val actual = detector.detect(frame).toMutableList()
                    assertFalse(frame.isRecycled)
                    assertEquals(expected.length(), actual.size)
                    for (i in 0 until expected.length()) {
                        val row = expected.getJSONArray(i)
                        val label = pantographLabels[row.getInt(5)]
                        val box = rescaleBox(Box(row.getDouble(0).toFloat(), row.getDouble(1).toFloat(),
                            row.getDouble(2).toFloat(), row.getDouble(3).toFloat()), 640, 640, 640, 640)
                        val match = actual.filter { it.className == label && abs(it.score-row.getDouble(4)) <= .005 }
                            .maxByOrNull { calculateIoU(it.boundingBox, box) }
                        assertNotNull("Missing fixture match for $label", match)
                        assertTrue(calculateIoU(requireNotNull(match).boundingBox, box) >= .98f)
                        actual.remove(match)
                    }
                    assertTrue(actual.isEmpty())
                }
            }
        } finally { frame.recycle() }
    }
}
