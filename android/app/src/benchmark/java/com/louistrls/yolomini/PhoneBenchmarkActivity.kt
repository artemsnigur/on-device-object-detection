package com.louistrls.yolomini

import android.app.Activity
import android.app.KeyguardManager
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.view.WindowManager
import android.widget.TextView
import com.google.mediapipe.tasks.core.TaskRunner
import com.google.mediapipe.tasks.vision.core.BaseVisionTaskApi
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.Executors

class PhoneBenchmarkActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor { task -> Thread(task, "phone-detector-benchmark") }
    private val bitmaps = mutableListOf<Bitmap>()
    private val records = JSONArray()
    private val blocks = JSONArray()
    private lateinit var config: JSONObject
    private lateinit var output: File
    private lateinit var text: TextView
    @Volatile private var resumed = false
    @Volatile private var phase = "initializing"
    private var nextBlock = 0
    private var decodeMs = 0.0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        text = TextView(this).apply { textSize = 21f; setPadding(32, 64, 32, 32) }
        setContentView(text)
        config = JSONObject(assets.open("phone_benchmark/run_config.json").bufferedReader().use { it.readText() })
        output = File(filesDir, "phone_benchmark/${config.getString("run_id")}").apply { mkdirs() }
        worker.execute { safely { initialize() } }
    }

    override fun onResume() { super.onResume(); resumed = true }
    override fun onPause() { resumed = false; super.onPause() }
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (intent.getStringExtra("command") == "next" && phase == "ready") {
            phase = "scheduled"
            worker.execute { safely { measureBlock() } }
        }
    }

    private fun safely(action: () -> Unit) {
        try { action() } catch (error: Throwable) {
            phase = "error"
            persist("error", error.stackTraceToString())
            releaseBitmaps()
        }
    }

    private fun initialize() {
        check(applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0)
        check(!Debug.isDebuggerConnected() && !Debug.waitingForDebugger())
        check(!Build.FINGERPRINT.contains("generic") && !Build.MODEL.contains("sdk_gphone"))
        val modelNames = config.getJSONObject("models").keys().asSequence().toList()
        check(modelNames.isNotEmpty())
        for (key in modelNames) {
            val model = config.getJSONObject("models").getJSONObject(key)
            check(hashAsset(model.getString("asset")) == model.getString("sha256"))
        }
        val images = config.getJSONArray("images")
        check(images.length() == 78 && config.getInt("warmup_calls") == 10)
        val schedule = config.getJSONArray("block_order")
        check(schedule.length() == config.getInt("passes_per_model")*modelNames.size)
        for (i in 0 until schedule.length()) check(schedule.getJSONObject(i).getString("model") in modelNames)
        val decodeStart = SystemClock.elapsedRealtimeNanos()
        for (index in 0 until images.length()) {
            val image = images.getJSONObject(index)
            val path = "phone_benchmark/images/${image.getString("file_name")}"
            check(hashAsset(path) == image.getString("sha256"))
            val bitmap = assets.open(path).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inScaled = false
            }) } ?: error("Cannot decode image ${image.getInt("id")}")
            check(bitmap.width == image.getInt("width") && bitmap.height == image.getInt("height"))
            bitmaps.add(bitmap)
        }
        decodeMs = (SystemClock.elapsedRealtimeNanos()-decodeStart)/1e6
        phase = "ready"
        persist(phase)
    }

    private fun measureBlock() {
        val schedule = config.getJSONArray("block_order")
        check(nextBlock < schedule.length())
        val foregroundDeadline = SystemClock.elapsedRealtime() + 5000
        while (!resumed && SystemClock.elapsedRealtime() < foregroundDeadline) Thread.sleep(20)
        requireForeground()
        Thread.sleep(500) // Allow the Activity launch command to finish; outside all measurements.
        val plan = schedule.getJSONObject(nextBlock)
        val key = plan.getString("model")
        val block = JSONObject().put("block_order", nextBlock + 1).put("model", key)
            .put("pass", plan.getInt("pass")).put("position", plan.getInt("position")).put("before", conditions())
        phase = "running"
        persist(phase)
        val loadedAt = SystemClock.elapsedRealtimeNanos()
        // Exactly the application's constructors/default score and maxResults.
        val detector: FrameDetector = when (key) {
            "yolo" -> YoloDetector(this, DetectionModel.YOLO.assetName)
            "mobilenet" -> MobileNetDetector(this)
            "yolo26n" -> Yolo26Detector(this)
            "yolo11n" -> Yolo11Detector(this)
            "yolo26n_int8_mixed" -> Yolo26Int8MixedDetector(this)
            else -> error("Unknown detector")
        }
        block.put("model_load_ms", (SystemClock.elapsedRealtimeNanos() - loadedAt) / 1e6)
        detector.use {
            if (detector is MobileNetDetector && !File(output, "mediapipe_graph.json").exists()) {
                writeJson("mediapipe_graph.json", graphDiagnostics(detector))
            }
            val warmupIds = JSONArray()
            val warmupStarted = SystemClock.elapsedRealtimeNanos()
            repeat(config.getInt("warmup_calls")) { index ->
                requireForeground()
                detector.detect(bitmaps[index % bitmaps.size])
                warmupIds.put(config.getJSONArray("images").getJSONObject(index % bitmaps.size).getInt("id"))
            }
            block.put("warmup_image_ids", warmupIds).put("warmup_ms", (SystemClock.elapsedRealtimeNanos()-warmupStarted)/1e6)
                .put("after_warmup", conditions())
            val images = config.getJSONArray("images")
            for (index in bitmaps.indices) {
                requireForeground()
                val bitmap = bitmaps[index]
                // Only this call is timed: ready Bitmap -> final original-pixel detections.
                val started = SystemClock.elapsedRealtimeNanos()
                val detections = detector.detect(bitmap)
                val elapsedNs = SystemClock.elapsedRealtimeNanos() - started
                check(!bitmap.isRecycled && elapsedNs > 0)
                for (result in detections) {
                    val box = result.boundingBox
                    check(result.className in pantographLabels && result.score.isFinite() && result.score in 0.20f..1f)
                    check(listOf(box.left, box.top, box.right, box.bottom).all { it.isFinite() })
                    check(box.area > 0 && box.left >= 0 && box.top >= 0 && box.right <= bitmap.width && box.bottom <= bitmap.height)
                }
                val image = images.getJSONObject(index)
                records.put(JSONObject().put("image_id", image.getInt("id")).put("file_name", image.getString("file_name"))
                    .put("model", key).put("pass", plan.getInt("pass")).put("block_order", nextBlock + 1)
                    .put("image_order", index + 1).put("elapsed_ns", elapsedNs).put("elapsed_ms", elapsedNs / 1e6)
                    .put("detections", detections.size).put("status", "ok"))
            }
        }
        block.put("after", conditions()).put("images_ok", bitmaps.size)
        blocks.put(block)
        nextBlock += 1
        phase = if (nextBlock == schedule.length()) "complete" else "ready"
        persist(phase)
        if (phase == "complete") releaseBitmaps()
    }

    private fun requireForeground() {
        val power = getSystemService(PowerManager::class.java)
        val keyguard = getSystemService(KeyguardManager::class.java)
        check(resumed && power.isInteractive && !keyguard.isKeyguardLocked) { "Benchmark must remain foreground and unlocked" }
        check(!Debug.isDebuggerConnected() && !Debug.waitingForDebugger())
    }

    private fun conditions(): JSONObject {
        val battery = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val power = getSystemService(PowerManager::class.java)
        val temperature = battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)?.takeUnless { it == Int.MIN_VALUE }
        return JSONObject().put("elapsed_realtime_ns", SystemClock.elapsedRealtimeNanos())
            .put("process_cpu_ms", android.os.Process.getElapsedCpuTime())
            .put("battery_temperature_c", temperature?.let { it / 10.0 } ?: JSONObject.NULL)
            .put("battery_level", battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1))
            .put("battery_status", battery?.getIntExtra(BatteryManager.EXTRA_STATUS, -1))
            .put("battery_plugged", battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1))
            .put("power_save_mode", power.isPowerSaveMode)
            .put("thermal_status", if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else JSONObject.NULL)
            .put("resumed", resumed).put("interactive", power.isInteractive)
    }

    private fun persist(state: String, error: String? = null) {
        val result = JSONObject().put("run_id", config.getString("run_id")).put("state", state)
            .put("blocks_completed", nextBlock).put("records", records).put("blocks", blocks)
            .put("application_id", packageName).put("debuggable", applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
            .put("debugger_connected", Debug.isDebuggerConnected()).put("worker_thread", Thread.currentThread().name)
            .put("device_model", Build.MODEL).put("sdk_int", Build.VERSION.SDK_INT)
            .put("runtime_version", TensorFlowLite.runtimeVersion()).put("runtime_artifact", "com.google.ai.edge.litert:litert:1.4.2")
            .put("mediapipe_version", "tasks-vision:1.1.1").put("predecode_ms", decodeMs)
        if (error != null) result.put("error", error)
        writeJson("results.json", result)
        writeJson("state.json", JSONObject().put("run_id", config.getString("run_id")).put("state", state)
            .put("blocks_completed", nextBlock).put("measurements", records.length()).apply { if (error != null) put("error", error) })
        val totalBlocks = config.getJSONArray("block_order").length()
        val totalMeasurements = totalBlocks*config.getJSONArray("images").length()
        runOnUiThread { text.text = "YoloMini CPU Benchmark\n\n$state\nBlocks $nextBlock/$totalBlocks\nMeasurements ${records.length()}/$totalMeasurements\n\nKeep this screen open.\nThe installed YoloMini and its data are untouched." }
    }

    private fun writeJson(name: String, value: JSONObject) {
        val temporary = File(output, "$name.tmp")
        temporary.writeText(value.toString(2))
        check(temporary.renameTo(File(output, name)))
    }

    private fun hashAsset(path: String): String = assets.open(path).use { stream ->
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(65536)
        while (true) { val count = stream.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) }
        digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun graphDiagnostics(wrapper: MobileNetDetector): JSONObject {
        val field = MobileNetDetector::class.java.getDeclaredField("detector").apply { isAccessible = true }
        val detector = field.get(wrapper) as ObjectDetector
        val runner = BaseVisionTaskApi::class.java.getDeclaredField("runner").apply { isAccessible = true }
        val nodes = (runner.get(detector) as TaskRunner).calculatorGraphConfig.nodeList.filter {
            it.calculator in setOf("NonMaxSuppressionCalculator", "TensorsToDetectionsCalculator", "ImageToTensorCalculator")
        }
        return JSONObject().put("sdk", "tasks-vision:1.1.1").put("nodes", JSONArray(nodes.map {
            JSONObject().put("calculator", it.calculator).put("configuration", it.toString())
        }))
    }

    private fun releaseBitmaps() { bitmaps.forEach { if (!it.isRecycled) it.recycle() }; bitmaps.clear() }
    override fun onDestroy() {
        resumed = false
        worker.execute { releaseBitmaps() }
        worker.shutdown()
        super.onDestroy()
    }
}
