package com.louistrls.yolomini

import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.mediapipe.tasks.core.TaskRunner
import com.google.mediapipe.tasks.vision.core.BaseVisionTaskApi
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.tensorflow.lite.TensorFlowLite

/** External validation data are streamed into app-private files, never packaged in either APK. */
@RunWith(AndroidJUnit4::class)
class ValidationComparisonTest {
    @Test
    fun compareValidationImagesWithApplicationDetectors() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val arguments = InstrumentationRegistry.getArguments()
        val inputArgument = arguments.getString("comparisonInput")
        assumeTrue("Run scripts/model_comparison.py to supply validation data", inputArgument != null)
        val context = instrumentation.targetContext
        val input = File(context.filesDir, requireNotNull(inputArgument))
        val config = JSONObject(File(input, "run_config.json").readText())
        val runId = config.getString("run_id")
        val output = File(context.filesDir, "model_comparison/output/$runId").apply { mkdirs() }
        val images = config.getJSONArray("images")
        val categories = config.getJSONArray("categories")
        val categoryIds = (0 until categories.length()).associate {
            val category = categories.getJSONObject(it)
            category.getString("name") to category.getInt("id")
        }
        check(categoryIds.keys == pantographLabels.toSet())
        val score = config.getDouble("ap_score_threshold").toFloat()
        val limit = config.getInt("max_detections_per_image")
        val completion = JSONObject().put("run_id", runId).put("complete", false)
            .put("device_model", Build.MODEL).put("sdk_int", Build.VERSION.SDK_INT)
            .put("runtime_version", TensorFlowLite.runtimeVersion())
            .put("abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
        File(output, "completion.json").writeText(completion.toString(2))
        var imageErrors = 0
        try {
            val models = listOf("yolo" to DetectionModel.YOLO, "mobilenet" to DetectionModel.MOBILE_NET,
                "yolo26n" to DetectionModel.YOLO26N, "yolo11n" to DetectionModel.YOLO11N,
                "yolo26n_int8_mixed" to DetectionModel.YOLO26N_INT8_MIXED)
            val requested = if (config.has("models_to_run")) {
                val array = config.getJSONArray("models_to_run")
                (0 until array.length()).map { array.getString(it) }.toSet().also { keys ->
                    check(keys.isNotEmpty() && keys.all { key -> models.any { it.first == key } })
                }
            } else setOf("yolo", "mobilenet") // Preserve the historical two-model command.
            for ((key, model) in models.filter { it.first in requested }) {
                val expectedHash = config.getJSONObject("models").getJSONObject(key).getString("sha256")
                val actualHash = context.assets.open(model.assetName).use { stream ->
                    val digest = MessageDigest.getInstance("SHA-256")
                    val buffer = ByteArray(65536)
                    while (true) {
                        val count = stream.read(buffer)
                        if (count < 0) break
                        digest.update(buffer, 0, count)
                    }
                    digest.digest().joinToString("") { "%02x".format(it) }
                }
                check(expectedHash == actualHash) { "Packaged model hash mismatch: $model" }
                val loadStarted = SystemClock.elapsedRealtimeNanos()
                val detector: FrameDetector = when (model) {
                    DetectionModel.YOLO -> YoloDetector(context, model.assetName, score, limit)
                    DetectionModel.MOBILE_NET -> MobileNetDetector(context, score, limit)
                    DetectionModel.YOLO26N -> Yolo26Detector(context, score, limit)
                    DetectionModel.YOLO11N -> Yolo11Detector(context, score, limit)
                    DetectionModel.YOLO26N_INT8_MIXED -> Yolo26Int8MixedDetector(context, score, limit)
                }
                val loadMs = (SystemClock.elapsedRealtimeNanos() - loadStarted) / 1e6
                val predictions = JSONArray()
                val perImage = JSONArray()
                detector.use {
                    if (detector is MobileNetDetector) {
                        File(output, "mediapipe_graph_diagnostics.json").writeText(graphDiagnostics(detector).toString(2))
                    }
                    val first = images.getJSONObject(0)
                    val warmup = requireNotNull(BitmapFactory.decodeFile(File(input, first.getString("file_name")).path))
                    try { repeat(config.getInt("warmup_calls")) { detector.detect(warmup) } }
                    finally { warmup.recycle() }
                    for (index in 0 until images.length()) {
                        val image = images.getJSONObject(index)
                        try {
                        val file = File(input, image.getString("file_name"))
                        val hash = MessageDigest.getInstance("SHA-256").digest(file.readBytes())
                            .joinToString("") { "%02x".format(it) }
                        check(hash == image.getString("sha256")) { "Image hash mismatch: $file" }
                        val bitmap = requireNotNull(BitmapFactory.decodeFile(file.path)) { "Could not decode $file" }
                        try {
                            check(bitmap.width == image.getInt("width") && bitmap.height == image.getInt("height"))
                            // Same boundary as MainActivity, with no checklist, filter or camera.
                            val started = SystemClock.elapsedRealtimeNanos()
                            val results = detector.detect(bitmap)
                            val processingMs = (SystemClock.elapsedRealtimeNanos() - started) / 1e6
                            check(!bitmap.isRecycled && results.size <= limit)
                            for (result in results) {
                                val box = result.boundingBox
                                check(result.score.isFinite() && result.score >= score && result.score <= 1f)
                                check(listOf(box.left, box.top, box.right, box.bottom).all { it.isFinite() })
                                check(box.area > 0f && box.left >= 0f && box.top >= 0f)
                                check(box.right <= bitmap.width && box.bottom <= bitmap.height)
                                predictions.put(JSONObject().put("image_id", image.getInt("id"))
                                    .put("category_id", categoryIds.getValue(result.className))
                                    .put("score", result.score.toDouble())
                                    .put("bbox", JSONArray(listOf(box.left.toDouble(), box.top.toDouble(), box.width.toDouble(), box.height.toDouble()))))
                            }
                            val record = JSONObject().put("image_id", image.getInt("id"))
                                .put("file_name", image.getString("file_name")).put("status", "ok")
                                .put("detections", results.size).put("processing_ms", processingMs)
                            if (detector is Yolo26Detector) {
                                record.put("tensors", yolo26Diagnostics(detector, image.getInt("id"), config, output))
                            }
                            if (detector is Yolo26Int8MixedDetector) {
                                record.put("tensors", yolo26Diagnostics(detector.core, image.getInt("id"), config, output, "yolo26n_int8_mixed"))
                            }
                            if (detector is Yolo11Detector) {
                                record.put("tensors", yolo11Diagnostics(detector, image.getInt("id"), config, output))
                            }
                            perImage.put(record)
                        } finally { bitmap.recycle() }
                        } catch (error: Throwable) {
                            imageErrors++
                            perImage.put(JSONObject().put("image_id", image.getInt("id"))
                                .put("file_name", image.getString("file_name")).put("status", "error")
                                .put("error", error.stackTraceToString()))
                        }
                        if ((index + 1) % 10 == 0 || index == images.length() - 1) {
                            instrumentation.sendStatus(0, Bundle().apply {
                                putString("stream", "\nCOMPARISON $key ${index + 1}/${images.length()}\n")
                            })
                        }
                    }
                }
                File(output, "${key}_predictions.coco.json").writeText(predictions.toString())
                File(output, "${key}_per_image.json").writeText(perImage.toString(2))
                completion.put(key, JSONObject().put("images_processed", perImage.length())
                    .put("model_sha256", actualHash).put("model_load_ms", loadMs)
                    .put("predictions", predictions.length()).put("warmup_calls", config.getInt("warmup_calls")))
                File(output, "completion.json").writeText(completion.toString(2))
            }
            completion.put("image_errors", imageErrors).put("complete", imageErrors == 0)
            check(imageErrors == 0) { "$imageErrors image execution errors; see per-image records" }
        } catch (error: Throwable) {
            completion.put("error", error.stackTraceToString())
            throw error
        } finally {
            File(output, "completion.json").writeText(completion.toString(2))
        }
    }

    private fun yolo26Diagnostics(detector: Yolo26Detector, imageId: Int, config: JSONObject, output: File, key: String = "yolo26n"): JSONObject {
        fun bytes(field: String): ByteArray {
            val property = Yolo26Detector::class.java.getDeclaredField(field).apply { isAccessible = true }
            val buffer = (property.get(detector) as ByteBuffer).asReadOnlyBuffer().apply { rewind() }
            return ByteArray(buffer.remaining()).also { buffer.get(it) }
        }
        fun hash(data: ByteArray) = MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
        val input = bytes("inputBuffer")
        val raw = bytes("outputBuffer")
        val values = FloatArray(300 * 6)
        ByteBuffer.wrap(raw).order(ByteOrder.nativeOrder()).asFloatBuffer().get(values)
        check(values.all { it.isFinite() })
        for (row in 0 until 300) {
            check(values[row*6+4] in 0f..1f)
            val id = values[row*6+5]
            check(id == id.toInt().toFloat() && id.toInt() in pantographLabels.indices)
        }
        val rawName = "diagnostics/${key}_output_$imageId.bin"
        File(output, rawName).apply { parentFile?.mkdirs(); writeBytes(raw) }
        val record = JSONObject().put("input_sha256", hash(input)).put("output_sha256", hash(raw))
            .put("raw_output_file", rawName).put("all_values_finite", true)
        val selected = config.optJSONArray("diagnostic_input_image_ids") ?: JSONArray()
        if ((0 until selected.length()).any { selected.getInt(it) == imageId }) {
            val inputName = "diagnostics/${key}_input_$imageId.bin"
            File(output, inputName).writeBytes(input)
            record.put("input_file", inputName)
        }
        return record
    }

    private fun yolo11Diagnostics(detector: Yolo11Detector, imageId: Int, config: JSONObject, output: File): JSONObject {
        fun bytes(name: String): ByteArray {
            val field = Yolo11Detector::class.java.getDeclaredField(name).apply { isAccessible = true }
            val buffer = (field.get(detector) as ByteBuffer).asReadOnlyBuffer().apply { rewind() }
            return ByteArray(buffer.remaining()).also { buffer.get(it) }
        }
        fun hash(data: ByteArray) = MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
        val input = bytes("inputBuffer"); val raw = bytes("outputBuffer")
        val values = FloatArray(9*8400)
        ByteBuffer.wrap(raw).order(ByteOrder.nativeOrder()).asFloatBuffer().get(values)
        check(values.all { it.isFinite() })
        check((4*8400 until values.size).all { values[it] in 0f..1f })
        val name = "diagnostics/yolo11n_output_$imageId.bin"
        File(output, name).apply { parentFile?.mkdirs(); writeBytes(raw) }
        val result = JSONObject().put("input_sha256", hash(input)).put("output_sha256", hash(raw))
            .put("raw_output_file", name).put("all_values_finite", true)
        val ids = config.optJSONArray("diagnostic_input_image_ids") ?: JSONArray()
        if ((0 until ids.length()).any { ids.getInt(it) == imageId }) {
            val filename = "diagnostics/yolo11n_input_$imageId.bin"
            File(output, filename).writeBytes(input); result.put("input_file", filename)
        }
        return result
    }

    private fun graphDiagnostics(wrapper: MobileNetDetector): JSONObject {
        // Read-only diagnostics for this pinned SDK. Reflection stays in the test APK.
        val detectorField = MobileNetDetector::class.java.getDeclaredField("detector").apply { isAccessible = true }
        val detector = detectorField.get(wrapper) as ObjectDetector
        val runnerField = BaseVisionTaskApi::class.java.getDeclaredField("runner").apply { isAccessible = true }
        val graph = (runnerField.get(detector) as TaskRunner).calculatorGraphConfig
        val nodes = graph.nodeList.filter {
            it.calculator in setOf("NonMaxSuppressionCalculator", "TensorsToDetectionsCalculator", "ImageToTensorCalculator", "DetectionsDeduplicateCalculator")
        }
        check(nodes.any { it.calculator == "NonMaxSuppressionCalculator" }) { "Could not inspect MediaPipe NMS" }
        return JSONObject().put("sdk", "tasks-vision:1.1.1")
            .put("nodes", JSONArray(nodes.map { JSONObject().put("calculator", it.calculator).put("configuration", it.toString()) }))
            .put("note", "Java ObjectDetectorOptions exposes scoreThreshold and maxResults, but no NMS IoU or class-aware selector.")
    }
}
