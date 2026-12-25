package com.louistrls.yolomini

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class DetectorIntegrationTest {
    @Test
    fun allCpuModelsDetectBrushesAfterRepeatedSwitches() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val frame = instrumentation.context.assets.open("pantograph_brushes.png").use {
            requireNotNull(BitmapFactory.decodeStream(it))
        }
        try {
            DetectorSession { model ->
                when (model) {
                    DetectionModel.YOLO -> YoloDetector(context, model.assetName)
                    DetectionModel.MOBILE_NET -> MobileNetDetector(context)
                    DetectionModel.YOLO26N -> Yolo26Detector(context)
                    DetectionModel.YOLO11N -> Yolo11Detector(context)
                    DetectionModel.YOLO26N_INT8_MIXED -> Yolo26Int8MixedDetector(context)
                }
            }.use { session ->
                repeat(3) {
                    for (model in DetectionModel.entries) {
                        session.select(model)
                        // Test both portrait and landscape frame-coordinate restoration.
                        for ((width, height) in listOf(frame.width to frame.height, 960 to 540, 540 to 960, 640 to 640)) {
                            val input = Bitmap.createScaledBitmap(frame, width, height, true)
                            try {
                                val started = SystemClock.elapsedRealtimeNanos()
                                val results = session.detect(input)
                                val ms = (SystemClock.elapsedRealtimeNanos() - started) / 1_000_000.0
                                Log.i("DETECTOR_TEST", "$model ${width}x$height ${ms}ms: $results")
                                assertFalse("Detector must not recycle caller's frame", input.isRecycled)
                                assertTrue("$model should find pantograph brushes", results.any { it.className == "PANTOGRAPH BRUSHES" })
                                for (result in results) {
                                    assertTrue(result.className in pantographLabels)
                                    assertTrue(result.score in 0.2f..1f)
                                    val box = result.boundingBox
                                    assertTrue(box.area > 0f)
                                    assertTrue(box.left >= 0f && box.top >= 0f)
                                    assertTrue(box.right <= width && box.bottom <= height)
                                }
                            } finally {
                                if (input !== frame) input.recycle()
                            }
                        }
                    }
                }
            }
        } finally {
            frame.recycle()
        }
    }
}
