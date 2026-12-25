package com.louistrls.yolomini

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    // Boxes are expected already in this view's (screen) pixel coordinates
    private var results: List<DetectionResult> = emptyList()

    private val classColors = mapOf(
        "PANTOGRAPH STRUCTURE" to Color.parseColor("#FF9800"),
        "PANTOGRAPH BRUSHES" to Color.parseColor("#03A9F4"),
        "CLEANED BRUSHES" to Color.parseColor("#4CAF50"),
        "UNCLEANED BRUSHES" to Color.parseColor("#F44336"),
        "GROUND CONNECTOR" to Color.parseColor("#9C27B0")
    )

    init {
        setWillNotDraw(false)
    }

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 10f
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 55f
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val textBackgroundPaint = Paint().apply {
        style = Paint.Style.FILL
    }

    fun setResults(newResults: List<DetectionResult>) {
        results = newResults
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        // Our "memory" to know if a class has already been named on this frame
        val namedClasses = mutableSetOf<String>()

        for (result in results) {
            val box = result.boundingBox
            val baseColor = classColors[result.className] ?: Color.GRAY

            boxPaint.color = baseColor
            textBackgroundPaint.color = Color.argb(
                179,
                Color.red(baseColor),
                Color.green(baseColor),
                Color.blue(baseColor)
            )

            canvas.drawRect(box.left, box.top, box.right, box.bottom, boxPaint)

            val percentage = (result.score * 100).toInt()

            // Visual cleaning logic
            val label = if (namedClasses.contains(result.className)) {
                // The class already has its main label; we only keep the score.
                "$percentage%"
            } else {
                // This is the first time (the highest level of trust), we're using the full name
                namedClasses.add(result.className)
                "${result.className} $percentage%"
            }

            // The size of the background rectangle automatically adjusts to this new, shorter text.
            val textWidth = textPaint.measureText(label)
            val textHeight = textPaint.textSize

            canvas.drawRect(
                box.left,
                box.top - textHeight - 15f,
                box.left + textWidth + 20f,
                box.top,
                textBackgroundPaint
            )

            canvas.drawText(label, box.left + 10f, box.top - 15f, textPaint)
        }
    }
}