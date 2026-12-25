package com.louistrls.yolomini

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/** Five-class last.pt after 30 epochs; FP32 NCHW input and NMS-free [1,300,6] output. */
class Yolo26Detector(
    context: Context,
    private val scoreThreshold: Float = YoloDetector.CONFIDENCE_THRESHOLD,
    private val maxResults: Int = Int.MAX_VALUE,
    private val modelPath: String = DetectionModel.YOLO26N.assetName
) : FrameDetector {
    companion object {
        const val INPUT_SIZE = 640
        const val OUTPUT_ROWS = 300
    }

    private val interpreter: Interpreter
    private val inputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val outputBuffer = ByteBuffer.allocateDirect(OUTPUT_ROWS * 6 * 4).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
    private val outputValues = FloatArray(OUTPUT_ROWS * 6)
    private var closed = false

    init {
        require(scoreThreshold.isFinite() && scoreThreshold in 0f..1f)
        require(maxResults > 0)
        val mapped = context.assets.openFd(modelPath).use { descriptor ->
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
                require(it.getOutputTensor(0).shape().contentEquals(intArrayOf(1, OUTPUT_ROWS, 6)))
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
        writeYolo26Input(pixels, inputBuffer)
        outputBuffer.rewind()
        interpreter.run(inputBuffer, outputBuffer)
        outputBuffer.rewind()
        outputBuffer.asFloatBuffer().get(outputValues)
        return decodeYolo26Output(outputValues, bitmap.width, bitmap.height, scoreThreshold, maxResults)
    }

    override fun close() {
        if (closed) return
        closed = true
        interpreter.close()
    }
}
