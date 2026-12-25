package com.louistrls.yolomini

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.widget.Button
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "YoloMini"
        private const val MODEL_PREFERENCE = "detection_model"
        private const val TASK_STATE = "current_task"
        private const val DETECTION_DURATION_THRESHOLD = 2000L
        private const val CONFIDENCE_THRESHOLD = 0.70f
    }

    // Checklist and validation state are used only on the UI thread.
    private var currentTaskIndex = 0
    private var isAutoValidationEnabled = false
    private var isSmartFilterEnabled = true
    private var targetDetectionStartTime = 0L
    private lateinit var overlayView: OverlayView
    private lateinit var previewView: PreviewView
    private lateinit var telemetryText: TextView
    private lateinit var modelSelector: RadioGroup
    private var updatingModelSelector = false

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var ioExecutor: ExecutorService
    private lateinit var detectorSession: DetectorSession
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalyzer: ImageAnalysis? = null
    @Volatile private var closing = false
    @Volatile private var requestedModel = DetectionModel.YOLO
    // Invalidate old results immediately, even while native inference is still running.
    @Volatile private var detectorGeneration = 0

    // Only the camera executor accesses these and the detector session.
    private var failedGeneration = -1
    private var frameCounter = 0
    private var lastFpsTimestamp = 0L
    private var currentFps = 0.0

    private val requiredPermissions = if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
        arrayOf(Manifest.permission.CAMERA, Manifest.permission.WRITE_EXTERNAL_STORAGE)
    } else arrayOf(Manifest.permission.CAMERA)

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        if (hasPermission(Manifest.permission.CAMERA)) startCamera()
        else Toast.makeText(this, R.string.camera_permission_required, Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        currentTaskIndex = (savedInstanceState?.getInt(TASK_STATE) ?: 0).coerceIn(taskPlaylist.indices)
        overlayView = findViewById(R.id.overlay)
        overlayView.bringToFront()
        previewView = findViewById(R.id.viewFinder)
        telemetryText = findViewById(R.id.telemetryText)
        modelSelector = findViewById(R.id.modelSelector)
        cameraExecutor = Executors.newSingleThreadExecutor()
        ioExecutor = Executors.newSingleThreadExecutor()
        detectorSession = DetectorSession { model ->
            when (model) {
                DetectionModel.YOLO -> YoloDetector(applicationContext, model.assetName)
                DetectionModel.MOBILE_NET -> MobileNetDetector(applicationContext)
                DetectionModel.YOLO26N -> Yolo26Detector(applicationContext)
                DetectionModel.YOLO11N -> Yolo11Detector(applicationContext)
                DetectionModel.YOLO26N_INT8_MIXED -> Yolo26Int8MixedDetector(applicationContext)
                DetectionModel.YOLO26N_DYNAMIC -> Yolo26Detector(applicationContext, modelPath = model.assetName)
            }
        }
        val settingsPanel = findViewById<LinearLayout>(R.id.settingsPanel)
        findViewById<ImageButton>(R.id.settingsButton).setOnClickListener {
            settingsPanel.visibility = if (settingsPanel.visibility == View.GONE) View.VISIBLE else View.GONE
        }
        val savedModel = getPreferences(MODE_PRIVATE).getString(MODEL_PREFERENCE, null)
        requestedModel = DetectionModel.entries.firstOrNull { it.name == savedModel } ?: DetectionModel.YOLO
        setModelSelection(requestedModel)
        modelSelector.setOnCheckedChangeListener { _, checkedId ->
            if (!updatingModelSelector) {
                requestModel(when (checkedId) {
                    R.id.mobileNetRadio -> DetectionModel.MOBILE_NET
                    R.id.yolo26Radio -> DetectionModel.YOLO26N
                    R.id.yolo11Radio -> DetectionModel.YOLO11N
                    R.id.yolo26MixedRadio -> DetectionModel.YOLO26N_INT8_MIXED
                    R.id.yolo26DynamicRadio -> DetectionModel.YOLO26N_DYNAMIC
                    else -> DetectionModel.YOLO
                })
            }
        }
        findViewById<SwitchCompat>(R.id.autoValidationSwitch).setOnCheckedChangeListener { _, enabled ->
            isAutoValidationEnabled = enabled
            targetDetectionStartTime = 0L
        }
        findViewById<SwitchCompat>(R.id.smartFilterSwitch).setOnCheckedChangeListener { _, enabled ->
            isSmartFilterEnabled = enabled
        }
        findViewById<Button>(R.id.prevTaskButton).setOnClickListener {
            if (currentTaskIndex > 0) {
                currentTaskIndex--
                updateTaskUI()
            }
        }
        findViewById<Button>(R.id.nextTaskButton).setOnClickListener {
            if (currentTaskIndex < taskPlaylist.lastIndex) {
                currentTaskIndex++
                updateTaskUI()
            } else Toast.makeText(this, "Maintenance session finished !", Toast.LENGTH_LONG).show()
        }
        updateTaskUI()
        requestModel(requestedModel)
        if (requiredPermissions.all(::hasPermission)) startCamera()
        else requestPermissionLauncher.launch(requiredPermissions)
    }

    private fun setModelSelection(model: DetectionModel) {
        updatingModelSelector = true
        modelSelector.check(when (model) {
            DetectionModel.YOLO -> R.id.yoloRadio
            DetectionModel.MOBILE_NET -> R.id.mobileNetRadio
            DetectionModel.YOLO26N -> R.id.yolo26Radio
            DetectionModel.YOLO11N -> R.id.yolo11Radio
            DetectionModel.YOLO26N_INT8_MIXED -> R.id.yolo26MixedRadio
            DetectionModel.YOLO26N_DYNAMIC -> R.id.yolo26DynamicRadio
        })
        updatingModelSelector = false
    }

    private fun requestModel(model: DetectionModel) {
        requestedModel = model
        val generation = ++detectorGeneration
        targetDetectionStartTime = 0L
        overlayView.setResults(emptyList())
        telemetryText.text = getString(R.string.model_loading, model.displayName)
        // Initialization, inference, switching and closing share one worker.
        cameraExecutor.execute {
            if (closing || generation != detectorGeneration) return@execute
            try {
                detectorSession.select(model)
                frameCounter = 0
                currentFps = 0.0
                lastFpsTimestamp = SystemClock.elapsedRealtime()
                failedGeneration = -1
                runOnUiThread {
                    if (closing || generation != detectorGeneration) return@runOnUiThread
                    getPreferences(MODE_PRIVATE).edit().putString(MODEL_PREFERENCE, model.name).apply()
                    telemetryText.text = getString(R.string.model_ready, model.displayName)
                }
            } catch (error: Exception) {
                modelLoadFailed(model, generation, error)
            } catch (error: LinkageError) {
                modelLoadFailed(model, generation, error)
            }
        }
    }

    private fun modelLoadFailed(model: DetectionModel, generation: Int, error: Throwable) {
        Log.e(TAG, "Failed to load $model", error)
        val fallback = detectorSession.model
        runOnUiThread {
            if (closing || generation != detectorGeneration) return@runOnUiThread
            targetDetectionStartTime = 0L
            if (fallback != null) {
                requestedModel = fallback
                setModelSelection(fallback)
            }
            telemetryText.text = getString(R.string.model_error, model.displayName)
            Toast.makeText(this, telemetryText.text, Toast.LENGTH_LONG).show()
        }
    }

    private fun updateTaskUI() {
        targetDetectionStartTime = 0L
        overlayView.setResults(emptyList())
        findViewById<TextView>(R.id.taskInstructionText).text = taskPlaylist[currentTaskIndex].description
        findViewById<Button>(R.id.prevTaskButton).visibility = if (currentTaskIndex == 0) View.INVISIBLE else View.VISIBLE
        findViewById<Button>(R.id.nextTaskButton).text = if (currentTaskIndex == taskPlaylist.lastIndex) "Finish" else "Next Task"
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (closing) return@addListener
            try {
                val provider = future.get()
                cameraProvider = provider
                val resolution = ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY).build()
                val preview = Preview.Builder().setResolutionSelector(resolution).build()
                preview.surfaceProvider = previewView.surfaceProvider
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(resolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                imageAnalyzer = analysis
                analysis.setAnalyzer(cameraExecutor, ::processImageProxy)
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            } catch (error: Exception) {
                Log.e(TAG, "Camera initialization failed", error)
                Toast.makeText(this, "Could not start the camera.", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        val generation = detectorGeneration
        val model = requestedModel
        var bitmap: Bitmap? = null
        try {
            if (closing || generation == failedGeneration || detectorSession.model != model) return
            bitmap = ImageUtils.imageProxyToBitmap(imageProxy)
            val frameWidth = bitmap.width
            val frameHeight = bitmap.height
            // Same boundary for every model: upright Bitmap -> detections in frame pixels.
            // Includes resize, normalization, inference, decoding/NMS and input cleanup.
            // Excludes camera conversion/rotation, model loading, filtering and rendering.
            val started = SystemClock.elapsedRealtimeNanos()
            val detections = detectorSession.detect(bitmap)
            val processingMs = (SystemClock.elapsedRealtimeNanos() - started) / 1_000_000.0
            frameCounter++
            val now = SystemClock.elapsedRealtime()
            val elapsed = now - lastFpsTimestamp
            if (elapsed >= 1000) {
                currentFps = frameCounter * 1000.0 / elapsed
                frameCounter = 0
                lastFpsTimestamp = now
            }
            val fps = currentFps
            runOnUiThread {
                if (closing || generation != detectorGeneration) return@runOnUiThread
                if (!lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) return@runOnUiThread
                val width = overlayView.width
                val height = overlayView.height
                if (width == 0 || height == 0) return@runOnUiThread
                val allDetections = detections.map {
                    it.copy(boundingBox = mapFillCenter(it.boundingBox, frameWidth, frameHeight, width, height))
                }
                val task = taskPlaylist[currentTaskIndex]
                overlayView.setResults(if (isSmartFilterEnabled) {
                    allDetections.filter { it.className in task.targetClasses }
                } else allDetections)
                telemetryText.text = getString(R.string.telemetry_model, model.displayName, processingMs, fps)
                autoValidate(allDetections)
            }
        } catch (error: Exception) {
            failedGeneration = generation
            Log.e(TAG, "$model frame processing failed", error)
            runOnUiThread {
                if (closing || generation != detectorGeneration) return@runOnUiThread
                targetDetectionStartTime = 0L
                overlayView.setResults(emptyList())
                telemetryText.setText(R.string.detection_error)
            }
        } finally {
            bitmap?.recycle()
            imageProxy.close()
        }
    }

    private fun autoValidate(detections: List<DetectionResult>) {
        if (!isAutoValidationEnabled) return
        val task = taskPlaylist[currentTaskIndex]
        val hasTarget = detections.any { it.className in task.targetClasses && it.score >= CONFIDENCE_THRESHOLD }
        val now = SystemClock.elapsedRealtime()
        if (!hasTarget) {
            targetDetectionStartTime = 0L
        } else if (targetDetectionStartTime == 0L) {
            targetDetectionStartTime = now
        } else if (now - targetDetectionStartTime >= DETECTION_DURATION_THRESHOLD) {
            targetDetectionStartTime = 0L
            triggerVibration()
            captureAndSaveProof(task.description)
            if (currentTaskIndex < taskPlaylist.lastIndex) {
                currentTaskIndex++
                updateTaskUI()
                Toast.makeText(this, "Evidence captured! Moving on...", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Inspection complete!", Toast.LENGTH_LONG).show()
                findViewById<SwitchCompat>(R.id.autoValidationSwitch).isChecked = false
            }
        }
    }

    private fun triggerVibration() {
        val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            (getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager).defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createOneShot(200, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(200)
        }
    }

    private fun captureAndSaveProof(taskName: String) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q && !hasPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)) {
            Toast.makeText(this, R.string.proof_save_failed, Toast.LENGTH_LONG).show()
            return
        }
        val baseBitmap = previewView.bitmap ?: return
        val proofBitmap = try {
            baseBitmap.copy(Bitmap.Config.ARGB_8888, true)
        } finally {
            baseBitmap.recycle()
        }
        overlayView.draw(Canvas(proofBitmap))
        ioExecutor.execute {
            val safeTaskName = taskName.take(15).replace(Regex("[^A-Za-z0-9]"), "_")
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "Audit_${safeTaskName}_${System.currentTimeMillis()}.jpg")
                put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/YoloMini")
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
            }
            var uri: android.net.Uri? = null
            try {
                uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: error("Could not create the evidence image")
                val written = contentResolver.openOutputStream(uri)?.use {
                    proofBitmap.compress(Bitmap.CompressFormat.JPEG, 95, it)
                } ?: false
                check(written) { "Could not write the evidence image" }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    contentResolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
                }
            } catch (error: Exception) {
                uri?.let { runCatching { contentResolver.delete(it, null, null) } }
                Log.e(TAG, "Could not save evidence", error)
                runOnUiThread {
                    if (!closing) Toast.makeText(this, R.string.proof_save_failed, Toast.LENGTH_LONG).show()
                }
            } finally {
                proofBitmap.recycle()
            }
        }
    }

    private fun hasPermission(permission: String) =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putInt(TASK_STATE, currentTaskIndex)
        super.onSaveInstanceState(outState)
    }

    override fun onStop() {
        targetDetectionStartTime = 0L
        super.onStop()
    }

    override fun onDestroy() {
        closing = true
        detectorGeneration++
        imageAnalyzer?.clearAnalyzer()
        cameraProvider?.unbindAll()
        // Close after the in-flight frame, on the same worker that owns the native detector.
        cameraExecutor.execute {
            try {
                detectorSession.close()
            } catch (error: Exception) {
                Log.e(TAG, "Could not close detector", error)
            }
        }
        cameraExecutor.shutdown()
        ioExecutor.shutdown() // Let queued evidence writes finish.
        super.onDestroy()
    }
}
