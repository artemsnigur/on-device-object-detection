package com.louistrls.yolomini

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class YoloDetector(
    context: Context,
    modelPath: String,
    private val confidenceThreshold: Float = CONFIDENCE_THRESHOLD,
    private val maxResults: Int = Int.MAX_VALUE
) : FrameDetector {

    companion object {
        const val INPUT_SIZE = 640     // The model takes a 640x640 image
        const val NUM_ANCHORS = 8400   // and returns 8400 candidate boxes

        // Minimum class score for a box to be kept at all.
        // Temporarily lowered from 0.7 for testing with photos the model was not trained on.
        const val CONFIDENCE_THRESHOLD = 0.2f

        // Boxes of the same class overlapping more than this are considered duplicates
        const val IOU_THRESHOLD = 0.45f
    }

    private var interpreter: Interpreter

    // Must match the "names" in the model metadata, in the same order
    private val labels = pantographLabels

    // Variables for dynamic quantization (INT8 vs Float32)
    private val isInputQuantized: Boolean
    private val isOutputQuantized: Boolean
    private var inputScale = 1.0f
    private var inputZeroPoint = 0
    private var outputScale = 1.0f
    private var outputZeroPoint = 0
    private var isOutputUInt8 = false

    // Buffers are created once here and reused for every frame
    // (before, ~7 MB of new buffers and bitmaps were allocated for each camera frame)
    private val inputBuffer: ByteBuffer
    private val outputBuffer: ByteBuffer
    private val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
    private val outputValues = FloatArray((4 + labels.size) * NUM_ANCHORS)

    init {
        require(confidenceThreshold.isFinite() && confidenceThreshold in 0f..1f)
        require(maxResults > 0)
        val mappedByteBuffer = context.assets.openFd(modelPath).use { descriptor ->
            FileInputStream(descriptor.fileDescriptor).use { stream ->
                stream.channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }
        // Both detectors start on CPU. Initialize, use and close on the camera executor.
        interpreter = Interpreter(mappedByteBuffer, Interpreter.Options().setNumThreads(4))
        val inputTensor = interpreter.getInputTensor(0)
        val outputTensor = interpreter.getOutputTensor(0)

        // Automatic detection of AI's export format
        isInputQuantized = inputTensor.dataType() == DataType.INT8 || inputTensor.dataType() == DataType.UINT8
        isOutputQuantized = outputTensor.dataType() == DataType.INT8 || outputTensor.dataType() == DataType.UINT8
        isOutputUInt8 = outputTensor.dataType() == DataType.UINT8

        if (isInputQuantized) {
            inputScale = inputTensor.quantizationParams().scale
            inputZeroPoint = inputTensor.quantizationParams().zeroPoint
        }
        if (isOutputQuantized) {
            outputScale = outputTensor.quantizationParams().scale
            outputZeroPoint = outputTensor.quantizationParams().zeroPoint
        }

        // Intelligent memory allocation (1 byte or 4 bytes per value)
        val inputTypeSize = if (isInputQuantized) 1 else 4
        inputBuffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * inputTypeSize)
        inputBuffer.order(ByteOrder.nativeOrder())

        val outputTypeSize = if (isOutputQuantized) 1 else 4
        outputBuffer = ByteBuffer.allocateDirect(outputValues.size * outputTypeSize)
        outputBuffer.order(ByteOrder.nativeOrder())
    }

    // Takes a camera frame (already rotated upright) and returns the detections
    // in the pixel coordinates of that frame. Timing is shared by both models in MainActivity.
    // Converting them to screen coordinates is done by the caller (see mapFillCenter).
    override fun detect(bitmap: Bitmap): List<DetectionResult> {
        // Stretch to 640x640 without keeping the aspect ratio: the training dataset (Roboflow export)
        // was stretched the same way, and keeping the aspect ratio lowers the scores on its images.
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        try {
            resizedBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        } finally {
            if (resizedBitmap !== bitmap) resizedBitmap.recycle()
        }

        // Pixel Processing
        inputBuffer.rewind()
        for (pixelValue in pixels) {
            val r = ((pixelValue shr 16) and 0xFF) / 255.0f
            val g = ((pixelValue shr 8) and 0xFF) / 255.0f
            val b = (pixelValue and 0xFF) / 255.0f

            if (isInputQuantized) {
                inputBuffer.put(((r / inputScale) + inputZeroPoint).toInt().toByte())
                inputBuffer.put(((g / inputScale) + inputZeroPoint).toInt().toByte())
                inputBuffer.put(((b / inputScale) + inputZeroPoint).toInt().toByte())
            } else {
                inputBuffer.putFloat(r)
                inputBuffer.putFloat(g)
                inputBuffer.putFloat(b)
            }
        }
        inputBuffer.rewind()
        outputBuffer.rewind()

        interpreter.run(inputBuffer, outputBuffer)

        outputBuffer.rewind()

        // De-quantification to recover the true values
        if (isOutputQuantized) {
            for (i in outputValues.indices) {
                val byteVal = outputBuffer.get()
                val quantizedVal = if (isOutputUInt8) byteVal.toInt() and 0xFF else byteVal.toInt()
                outputValues[i] = (quantizedVal - outputZeroPoint) * outputScale
            }
        } else {
            outputBuffer.asFloatBuffer().get(outputValues)
        }

        return parseOutputs(outputValues, bitmap.width, bitmap.height)
    }

    // The output is a table of 9 rows x 8400 columns, one column per candidate box:
    // rows 0-3 = box center x, center y, width, height (0..1), rows 4-8 = score of each class.
    private fun parseOutputs(output: FloatArray, frameWidth: Int, frameHeight: Int): List<DetectionResult> {
        val results = mutableListOf<DetectionResult>()
        val numRows = 4 + labels.size
        val numCols = NUM_ANCHORS

        for (col in 0 until numCols) {
            var maxConfidence = 0f
            var classIndex = -1

            // Finding the class with the highest score for this box
            for (row in 4 until numRows) {
                val confidence = output[row * numCols + col]
                if (confidence > maxConfidence) {
                    maxConfidence = confidence
                    classIndex = row - 4
                }
            }

            if (maxConfidence >= confidenceThreshold) {
                // Coordinates are relative to the whole frame, so they are scaled by the frame size
                // (not the screen size: the screen shows a cropped version of the frame)
                val box = normalizedToPixels(
                    cx = output[0 * numCols + col],
                    cy = output[1 * numCols + col],
                    w = output[2 * numCols + col],
                    h = output[3 * numCols + col],
                    frameWidth = frameWidth,
                    frameHeight = frameHeight
                )
                if (box.area > 0f) results.add(DetectionResult(box, labels[classIndex], maxConfidence))
            }
        }

        return applyNMS(results, IOU_THRESHOLD).take(maxResults)
    }

    override fun close() = interpreter.close()
}
