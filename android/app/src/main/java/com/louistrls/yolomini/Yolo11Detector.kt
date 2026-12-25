package com.louistrls.yolomini

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/** Provided YOLO11n FP32; NCHW input and normalized [1,9,8400] raw head with class-aware NMS. */
class Yolo11Detector(
    context: Context,
    private val scoreThreshold: Float = YoloDetector.CONFIDENCE_THRESHOLD,
    private val maxResults: Int = Int.MAX_VALUE
) : FrameDetector {
    companion object {
        const val INPUT_SIZE = 640
        const val NUM_ANCHORS = 8400
    }

    private val interpreter: Interpreter
    private val inputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val outputBuffer = ByteBuffer.allocateDirect(NUM_ANCHORS * 9 * 4).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
    private val outputValues = FloatArray(NUM_ANCHORS * 9)
    private var closed = false

    init {
        require(scoreThreshold.isFinite() && scoreThreshold in 0f..1f)
        require(maxResults > 0)
        val mapped = context.assets.openFd(DetectionModel.YOLO11N.assetName).use { descriptor ->
            FileInputStream(descriptor.fileDescriptor).use { stream ->
                stream.channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }
        interpreter = Interpreter(mapped, Interpreter.Options().setNumThreads(4).setUseNNAPI(false).setUseXNNPACK(true)).also {
            try {
                require(it.inputTensorCount == 1 && it.outputTensorCount == 1)
                require(it.getInputTensor(0).dataType() == DataType.FLOAT32)
                require(it.getOutputTensor(0).dataType() == DataType.FLOAT32)
                require(it.getInputTensor(0).shape().contentEquals(intArrayOf(1, 3, INPUT_SIZE, INPUT_SIZE)))
                require(it.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 9, NUM_ANCHORS)))
            } catch (error: Throwable) {
                it.close()
                throw error
            }
        }
    }

    override fun detect(bitmap: Bitmap): List<DetectionResult> {
        check(!closed) { "Detector is closed" }
        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        try {
            resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        } finally {
            if (resized !== bitmap) resized.recycle()
        }
        // Same RGB/255 NCHW input contract as YOLO26n; separate output decoder.
        writeYolo26Input(pixels, inputBuffer)
        outputBuffer.rewind()
        interpreter.run(inputBuffer, outputBuffer)
        outputBuffer.rewind()
        outputBuffer.asFloatBuffer().get(outputValues)
        return decodeYolo11Output(outputValues, bitmap.width, bitmap.height, scoreThreshold, maxResults)
    }

    override fun close() {
        if (closed) return
        closed = true
        interpreter.close()
    }
}
