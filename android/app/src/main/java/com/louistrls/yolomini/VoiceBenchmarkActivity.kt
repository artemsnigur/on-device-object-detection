package com.louistrls.yolomini

import android.Manifest
import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.ClipData
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ActivityInfo
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.hardware.display.DisplayManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.Executors
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Voice-command benchmark for participants, English only. Part 1 runs YOLO26n INT8 mixed on the camera
 * with voice commands off and on in an off-on-on-off order. Part 2 runs the bundled recordings through
 * Vosk. Results stay on the phone until the participant shares or saves the ZIP.
 */
@SuppressLint("SetTextI18n")
class VoiceBenchmarkActivity : AppCompatActivity() {
    private lateinit var start: Button
    private lateinit var share: Button
    private lateinit var save: Button
    private lateinit var status: TextView
    private lateinit var summary: TextView
    private lateinit var progress: ProgressBar
    private lateinit var connection: RadioGroup
    private lateinit var previewView: PreviewView
    private val phoneId = View.generateViewId()
    private val glassesId = View.generateViewId()
    private val main = Handler(Looper.getMainLooper())
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val worker = Executors.newSingleThreadExecutor()

    private var running = false
    private var session: File? = null
    private var runId = ""
    private lateinit var protocol: JSONObject
    private var exportFile: File? = null

    // Detection part. Frames are only recorded while a block is active.
    private var cameraProvider: ProcessCameraProvider? = null
    private var detector: FrameDetector? = null
    private var voice: VoiceCommandListener? = null
    private var voiceListening = false
    private var commandsHeard = 0
    @Volatile private var activeBlock = -1
    private val frames = mutableListOf<JSONObject>() // guarded by itself
    private val blocks = JSONArray()

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        if (result.values.all { it }) begin()
        else Toast.makeText(this, "Camera and microphone access are needed for this test.", Toast.LENGTH_LONG).show()
    }
    private val createDocument = registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        val file = exportFile
        if (uri != null && file != null) worker.execute {
            try {
                requireNotNull(contentResolver.openOutputStream(uri)).use { out -> file.inputStream().use { it.copyTo(out) } }
                runOnUiThread { Toast.makeText(this, "Results ZIP saved", Toast.LENGTH_LONG).show() }
            } catch (e: Exception) {
                runOnUiThread { Toast.makeText(this, "Could not save the ZIP: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        protocol = JSONObject(assets.open("voice_benchmark/protocol.json").use { String(it.readBytes()) })
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(16), dp(20), dp(24)); setBackgroundColor(Color.rgb(18, 25, 36))
        }
        val scroll = ScrollView(this).apply { isFillViewport = true; addView(root) }
        setContentView(scroll)
        ViewCompat.setOnApplyWindowInsetsListener(scroll) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars()); view.setPadding(bars.left, bars.top, bars.right, bars.bottom); insets
        }
        root.addView(label("Voice benchmark", 25f, true))
        root.addView(label("Offline voice commands with the detector running", 15f))
        root.addView(label("${Build.MANUFACTURER} ${Build.MODEL}  |  Android ${Build.VERSION.RELEASE}", 13f))
        root.addView(label("Choose the setup for this run", 14f, true).apply { setPadding(0, dp(18), 0, dp(4)) })
        connection = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        for ((id, title) in listOf(phoneId to "Phone only", glassesId to "BT-40 connected")) {
            connection.addView(RadioButton(this).apply {
                this.id = id; text = title; textSize = 14f; setTextColor(Color.WHITE)
                buttonTintList = ColorStateList.valueOf(Color.rgb(154, 194, 255))
            }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
        connection.check(glassesId)
        root.addView(connection)
        root.addView(label("Place the phone so the camera sees a still scene, for example a printed photo, " +
            "and keep the room quiet. Do not touch the phone until the test says it is complete (about 5 minutes).", 14f))
        start = button("Start voice benchmark", true) {
            permissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
        }
        root.addView(start)
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply { max = 1000 }
        root.addView(progress, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(16)).apply { topMargin = dp(12); bottomMargin = dp(8) })
        status = label("Ready.", 15f)
        root.addView(status)
        previewView = PreviewView(this).apply { visibility = View.GONE }
        root.addView(previewView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(300)))
        share = button("Share results") { export { file ->
            val uri = FileProvider.getUriForFile(this, "$packageName.research.files", file)
            val send = Intent(Intent.ACTION_SEND).apply {
                type = "application/zip"; putExtra(Intent.EXTRA_STREAM, uri)
                clipData = ClipData.newRawUri("Voice benchmark results", uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(send, "Share voice benchmark results"))
        } }
        save = button("Save results ZIP") { export { file -> createDocument.launch(file.name) } }
        root.addView(share); root.addView(save)
        summary = label("", 14f)
        root.addView(summary)
        root.addView(label("Part 1 measures camera detection with voice commands off and on. Part 2 plays 1,240 bundled " +
            "recordings into the recognizer without using the microphone. No data leaves the phone unless you share it.", 12f))
        latestSession()?.let { showSummary(it) }
        render()
    }

    private fun begin() {
        if (running) return
        running = true; exportFile = null
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        runId = SimpleDateFormat("yyyyMMdd'T'HHmmss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date()) +
            "_" + UUID.randomUUID().toString().take(8)
        val folder = File(filesDir, "voice_research/sessions/$runId").apply { check(mkdirs()) }
        session = folder
        write("protocol.json", protocol)
        write("device.json", device())
        frames.clear(); commandsHeard = 0
        while (blocks.length() > 0) blocks.remove(0)
        summary.text = ""
        render()
        startDetection()
    }

    // ---- Part 1: detection with voice off and on ----

    private fun startDetection() {
        setStatus("Part 1 of 2: loading the detector and camera", 0)
        previewView.visibility = View.VISIBLE
        cameraExecutor.execute {
            try {
                detector = Yolo26Int8MixedDetector(applicationContext)
                runOnUiThread { bindCamera() }
            } catch (e: Exception) { runOnUiThread { fail("Could not load the detector", e) } }
        }
    }

    private fun bindCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get(); cameraProvider = provider
                val resolution = ResolutionSelector.Builder().setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY).build()
                val preview = Preview.Builder().setResolutionSelector(resolution).build().also { it.surfaceProvider = previewView.surfaceProvider }
                val analysis = ImageAnalysis.Builder().setResolutionSelector(resolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                analysis.setAnalyzer(cameraExecutor) { proxy ->
                    try {
                        val bitmap = ImageUtils.imageProxyToBitmap(proxy)
                        try {
                            val started = SystemClock.elapsedRealtimeNanos()
                            val rows = detector?.detect(bitmap) ?: emptyList()
                            val elapsed = SystemClock.elapsedRealtimeNanos() - started
                            val block = activeBlock
                            if (block >= 0) synchronized(frames) {
                                frames.add(JSONObject().put("block", block).put("t_ns", started).put("processing_ns", elapsed)
                                    .put("detections", rows.size).put("width", bitmap.width).put("height", bitmap.height))
                            }
                        } finally { bitmap.recycle() }
                    } catch (e: Exception) {
                        runOnUiThread { fail("Detection failed", e) }
                    } finally { proxy.close() }
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                val warmup = protocol.getJSONObject("detection").getInt("warmup_s")
                countdown("Part 1 of 2: warming up", warmup) { runBlock(0) }
            } catch (e: Exception) { fail("Could not start the camera", e) }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun runBlock(index: Int) {
        if (!running) return
        val plan = protocol.getJSONObject("detection").getJSONArray("blocks")
        if (index >= plan.length()) { finishDetection(); return }
        val wantVoice = plan.getJSONObject(index).getBoolean("voice")
        val begin: () -> Unit = {
            // A short settle period after switching the microphone; not measured.
            main.postDelayed({ measureBlock(index, wantVoice) }, 3000)
        }
        if (wantVoice && !voiceListening) {
            setStatus("Part 1 of 2: starting voice commands", blockProgress(index))
            val listener = voice ?: VoiceCommandListener(this, { commandsHeard++ }) { state ->
                if (running) when (state) {
                    VoiceCommandListener.State.LISTENING -> if (!voiceListening) { voiceListening = true; pendingVoiceStart?.invoke(); pendingVoiceStart = null }
                    VoiceCommandListener.State.ERROR -> fail("Voice commands could not start", null)
                    VoiceCommandListener.State.LOADING -> Unit
                }
            }.also { voice = it }
            pendingVoiceStart = begin
            listener.start()
        } else {
            if (!wantVoice && voiceListening) { voice?.stop(); voiceListening = false }
            begin()
        }
    }
    private var pendingVoiceStart: (() -> Unit)? = null

    private fun measureBlock(index: Int, voiceOn: Boolean) {
        if (!running) return
        val seconds = protocol.getJSONObject("detection").getInt("block_s")
        val before = conditions()
        val heardBefore = commandsHeard
        activeBlock = index
        countdown("Part 1 of 2: block ${index + 1} of 4, voice ${if (voiceOn) "on" else "off"}", seconds, index) {
            activeBlock = -1
            val after = conditions()
            val rows = synchronized(frames) { frames.filter { it.getInt("block") == index } }
            val times = rows.map { it.getLong("processing_ns") / 1e6 }
            val wall = (after.getLong("elapsed_realtime_ns") - before.getLong("elapsed_realtime_ns")) / 1e6
            val cpu = after.getLong("process_cpu_ms") - before.getLong("process_cpu_ms")
            blocks.put(JSONObject().put("block", index).put("voice", voiceOn).put("seconds", wall / 1000)
                .put("frames", rows.size).put("fps", rows.size / (wall / 1000))
                .put("processing_ms_median", if (times.isEmpty()) JSONObject.NULL else researchPercentile(times, .5))
                .put("processing_ms_p95", if (times.isEmpty()) JSONObject.NULL else researchPercentile(times, .95))
                .put("process_cpu_percent_one_core", 100 * cpu / wall).put("commands_heard", commandsHeard - heardBefore)
                .put("before", before).put("after", after).put("displays", displays()))
            runBlock(index + 1)
        }
    }

    private fun finishDetection() {
        voice?.close(); voice = null; voiceListening = false
        cameraProvider?.unbindAll()
        cameraExecutor.execute { detector?.close(); detector = null }
        previewView.visibility = View.GONE
        write("detection.json", JSONObject().put("blocks", blocks).put("frames", JSONArray(synchronized(frames) { frames.toList() }))
            .put("scope", "Camera frame to final detections, YOLO26n INT8 mixed; CPU is the whole process, 100% = one core"))
        startRecordings()
    }

    // ---- Part 2: bundled recordings ----

    private fun startRecordings() {
        setStatus("Part 2 of 2: preparing the voice model", 500)
        worker.execute {
            try {
                val modelDir = VoiceCommandListener(applicationContext, {}, {}).let { l -> l.installModel().also { l.close() } }
                val result = VoiceRecordingBenchmark(applicationContext, protocol).run(modelDir, { !running }) { done, total ->
                    if (done % 20 == 0 || done == total) runOnUiThread {
                        setStatus("Part 2 of 2: recordings $done of $total", 500 + 500 * done / total)
                    }
                }
                write("recordings.json", result)
                val summaryJson = VoiceBenchmarkSummary.create(runId, blocks, synchronized(frames) { frames.toList() }, result, conditions())
                write("summary.json", summaryJson)
                exportSync()
                runOnUiThread { complete(summaryJson) }
            } catch (e: Throwable) { runOnUiThread { fail("Recordings test failed", e) } }
        }
    }

    private fun complete(result: JSONObject) {
        running = false
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        setStatus("Benchmark complete. Please share the results ZIP.", 1000)
        showSummary(result)
        render()
    }

    private fun fail(message: String, error: Throwable?) {
        if (!running) return
        running = false; activeBlock = -1
        voice?.close(); voice = null; voiceListening = false
        cameraProvider?.unbindAll()
        previewView.visibility = View.GONE
        main.removeCallbacksAndMessages(null)
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        write("error.json", JSONObject().put("message", message).put("error", error?.stackTraceToString() ?: JSONObject.NULL)
            .put("blocks_completed", blocks.length()).put("conditions", conditions()))
        if (blocks.length() > 0) write("detection.json", JSONObject().put("blocks", blocks).put("status", "interrupted"))
        worker.execute { try { exportSync() } catch (_: Exception) { } }
        setStatus("$message. Saved results can still be shared. You can start again.", 0)
        render()
    }

    override fun onStop() {
        // Leaving the screen changes the conditions, so the run stops instead of continuing in the background.
        if (running) fail("The test was interrupted because the app left the screen", null)
        super.onStop()
    }

    // ---- Shared helpers ----

    private fun countdown(text: String, seconds: Int, block: Int = -1, done: () -> Unit) {
        val end = SystemClock.elapsedRealtime() + seconds * 1000L
        val tick = object : Runnable {
            override fun run() {
                if (!running) return
                val leftMs = end - SystemClock.elapsedRealtime()
                if (leftMs <= 0) { done(); return }
                val left = ((leftMs + 999) / 1000).toInt()
                setStatus("$text: ${left}s left", if (block >= 0) blockProgress(block) + (500 / 4) * (seconds - left) / seconds else 0)
                main.postDelayed(this, minOf(250L, leftMs))
            }
        }
        main.post(tick)
    }

    private fun blockProgress(index: Int) = 500 * index / 4

    private fun setStatus(text: String, value: Int) { status.text = text; progress.progress = value }

    private fun render() {
        start.isEnabled = !running
        for (i in 0 until connection.childCount) connection.getChildAt(i).isEnabled = !running
        val hasResult = latestZip() != null
        share.isEnabled = hasResult && !running; save.isEnabled = hasResult && !running
    }

    private fun showSummary(result: JSONObject) {
        val text = StringBuilder("Last run results\n\nDetection, YOLO26n INT8 mixed\n")
        val rows = result.optJSONArray("detection") ?: JSONArray()
        for (i in 0 until rows.length()) {
            val r = rows.getJSONObject(i)
            text.append(String.format(Locale.US, "Voice %s: %.2f FPS, %.1f ms per frame, CPU %.0f%%\n", r.getString("voice"),
                r.getDouble("fps"), r.getDouble("processing_ms_median"), r.getDouble("process_cpu_percent_one_core")))
        }
        text.append("\nRecordings: commands correct\n")
        val conditions = result.optJSONObject("recordings") ?: JSONObject()
        for (key in conditions.keys()) {
            val c = conditions.getJSONObject(key)
            text.append(String.format(Locale.US, "%s: %d of %d, false triggers %d of %d\n", key,
                c.getInt("correct"), c.getInt("commands"), c.getInt("false_triggers"), c.getInt("negatives")))
        }
        text.append("\nRun: ").append(result.optString("run_id", runId))
        summary.text = text.toString()
    }

    private fun export(action: (File) -> Unit) {
        val zip = exportFile ?: latestZip()
        if (zip != null) { exportFile = zip; action(zip) } else Toast.makeText(this, "No saved results", Toast.LENGTH_LONG).show()
    }

    private fun exportSync(): File {
        val folder = requireNotNull(session)
        val exports = File(cacheDir, "research_exports").apply { mkdirs() }
        val target = File(exports, "YoloMiniVoice_$runId.zip"); val temp = File(exports, "voice_$runId.tmp")
        val sums = JSONObject()
        for (f in folder.listFiles()!!.filter { it.isFile && it.name != "checksums.json" }) sums.put(f.name, researchSha(f.readBytes()))
        write("checksums.json", sums)
        ZipOutputStream(temp.outputStream()).use { z ->
            for (f in folder.listFiles()!!.filter { it.isFile }.sortedBy { it.name }) {
                z.putNextEntry(ZipEntry(f.name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry()
            }
        }
        check(temp.renameTo(target))
        File(filesDir, "voice_research/latest.txt").writeText(runId)
        exportFile = target
        return target
    }

    private fun latestZip(): File? = try {
        val id = File(filesDir, "voice_research/latest.txt").readText().trim()
        File(cacheDir, "research_exports/YoloMiniVoice_$id.zip").takeIf { researchSafeName(id) && it.isFile }
    } catch (_: Exception) { null }

    private fun latestSession(): JSONObject? = try {
        val id = File(filesDir, "voice_research/latest.txt").readText().trim()
        check(researchSafeName(id))
        JSONObject(File(filesDir, "voice_research/sessions/$id/summary.json").readText())
    } catch (_: Exception) { null }

    private fun write(name: String, json: JSONObject) {
        val folder = session ?: return
        val temp = File(folder, "$name.tmp"); temp.writeText(json.toString()); check(temp.renameTo(File(folder, name)))
    }

    private fun conditions(): JSONObject {
        val battery = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val power = getSystemService(PowerManager::class.java)
        val temp = battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        return JSONObject().put("elapsed_realtime_ns", SystemClock.elapsedRealtimeNanos()).put("process_cpu_ms", Process.getElapsedCpuTime())
            .put("battery_temperature_c", if (temp == null || temp == Int.MIN_VALUE) JSONObject.NULL else temp / 10.0)
            .put("battery_level", battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)).put("plugged", battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1))
            .put("thermal_status", if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else JSONObject.NULL)
            .put("power_save_mode", power.isPowerSaveMode)
    }

    private fun displays() = JSONArray().apply {
        for (d in getSystemService(DisplayManager::class.java).displays)
            put(JSONObject().put("id", d.displayId).put("name", d.name).put("mode", d.mode.toString()).put("state", d.state))
    }

    private fun device(): JSONObject {
        val info = ActivityManager.MemoryInfo(); getSystemService(ActivityManager::class.java).getMemoryInfo(info)
        val version = packageManager.getPackageInfo(packageName, 0).versionName
        return JSONObject().put("run_id", runId).put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL).put("device", Build.DEVICE)
            .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT).put("fingerprint", Build.FINGERPRINT)
            .put("supported_abis", JSONArray(Build.SUPPORTED_ABIS.toList())).put("cpu_cores", Runtime.getRuntime().availableProcessors())
            .put("soc_model", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else JSONObject.NULL)
            .put("ram_bytes", info.totalMem)
            .put("display_mode_selected", if (connection.checkedRadioButtonId == glassesId) "bt40_connected" else "phone_only")
            .put("displays", displays()).put("application_id", packageName).put("app_version", version)
            .put("debuggable", applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
            .put("microphone_permission", checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED)
            .put("vosk", "com.alphacephei:vosk-android:0.3.75, vosk-model-small-en-us-0.15").put("started", conditions())
    }

    private fun label(value: String, size: Float, bold: Boolean = false) = TextView(this).apply {
        text = value; textSize = size; setTextColor(if (size <= 13) Color.rgb(185, 200, 220) else Color.WHITE)
        if (bold) setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(0, dp(5), 0, dp(7))
    }

    private fun button(value: String, primary: Boolean = false, action: () -> Unit) = Button(this).apply {
        text = value; textSize = 15f; isAllCaps = false
        backgroundTintList = ColorStateList.valueOf(if (primary) Color.rgb(160, 199, 255) else Color.rgb(54, 70, 91))
        setTextColor(if (primary) Color.rgb(15, 30, 48) else Color.WHITE)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(52)).apply { topMargin = dp(5) }
        setOnClickListener { action() }
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        voice?.close(); cameraExecutor.execute { detector?.close() }
        cameraExecutor.shutdown(); worker.shutdown()
        super.onDestroy()
    }
}
