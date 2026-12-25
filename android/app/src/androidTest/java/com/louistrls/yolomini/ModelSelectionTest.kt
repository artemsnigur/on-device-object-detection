package com.louistrls.yolomini

import android.Manifest
import android.graphics.Bitmap
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.view.View
import android.widget.Button
import android.widget.ImageButton
import android.widget.RadioGroup
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class ModelSelectionTest {
    @Test
    fun liveCameraSwitchesModelsAndRestoresModelAndStepAfterRecreation() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val permission = instrumentation.uiAutomation.executeShellCommand(
            "pm grant ${context.packageName} ${Manifest.permission.CAMERA}"
        )
        ParcelFileDescriptor.AutoCloseInputStream(permission).use { it.readBytes() }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                it.findViewById<ImageButton>(R.id.settingsButton).performClick()
                it.findViewById<Button>(R.id.nextTaskButton).performClick()
            }
            for (model in listOf(DetectionModel.MOBILE_NET, DetectionModel.YOLO26N, DetectionModel.YOLO11N,
                DetectionModel.YOLO26N_INT8_MIXED, DetectionModel.YOLO, DetectionModel.YOLO26N_INT8_MIXED)) {
                scenario.onActivity {
                    it.findViewById<RadioGroup>(R.id.modelSelector).check(
                        when (model) {
                            DetectionModel.YOLO -> R.id.yoloRadio
                            DetectionModel.MOBILE_NET -> R.id.mobileNetRadio
                            DetectionModel.YOLO26N -> R.id.yolo26Radio
                            DetectionModel.YOLO11N -> R.id.yolo11Radio
                            DetectionModel.YOLO26N_INT8_MIXED -> R.id.yolo26MixedRadio
                        }
                    )
                }
                awaitFrames(scenario, model)
                scenario.onActivity {
                    assertEquals(taskPlaylist[1].description, it.findViewById<TextView>(R.id.taskInstructionText).text.toString())
                }
            }
            // Rapid requests while a frame or model load can still be in flight.
            scenario.onActivity {
                val selector = it.findViewById<RadioGroup>(R.id.modelSelector)
                repeat(5) {
                    selector.check(R.id.yoloRadio)
                    selector.check(R.id.mobileNetRadio)
                    selector.check(R.id.yolo26Radio)
                    selector.check(R.id.yolo11Radio)
                    selector.check(R.id.yolo26MixedRadio)
                }
            }
            awaitFrames(scenario, DetectionModel.YOLO26N_INT8_MIXED)
            scenario.recreate()
            awaitFrames(scenario, DetectionModel.YOLO26N_INT8_MIXED)
            scenario.onActivity {
                assertEquals(R.id.yolo26MixedRadio, it.findViewById<RadioGroup>(R.id.modelSelector).checkedRadioButtonId)
                assertEquals(taskPlaylist[1].description, it.findViewById<TextView>(R.id.taskInstructionText).text.toString())
                if (it.findViewById<View>(R.id.settingsPanel).visibility != View.VISIBLE) {
                    it.findViewById<ImageButton>(R.id.settingsButton).performClick()
                }
            }
            instrumentation.waitForIdleSync()
            val screenshot = requireNotNull(instrumentation.uiAutomation.takeScreenshot())
            try {
                File(context.filesDir, "five-model-settings.png").outputStream().use {
                    screenshot.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            } finally {
                screenshot.recycle()
            }
        }
    }

    private fun awaitFrames(scenario: ActivityScenario<MainActivity>, model: DetectionModel) {
        val deadline = SystemClock.elapsedRealtime() + 20000
        var telemetry = ""
        do {
            scenario.onActivity { telemetry = it.findViewById<TextView>(R.id.telemetryText).text.toString() }
            val fps = telemetry.substringAfter("System: ").substringBefore(" FPS").replace(',', '.').toDoubleOrNull()
            if (telemetry.contains(model.displayName) && telemetry.contains("Frame → detections:") && fps != null && fps > 0) return
            SystemClock.sleep(100)
        } while (SystemClock.elapsedRealtime() < deadline)
        fail("No live frames from $model. Last telemetry: $telemetry")
    }
}
