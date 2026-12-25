package com.louistrls.yolomini

import kotlin.math.max
import kotlin.math.min

/** ZIP decode_raw.py contract: normalized channels-first xywh, five probabilities, class-aware NMS. */
internal fun decodeYolo11Output(
    output: FloatArray, frameWidth: Int, frameHeight: Int,
    scoreThreshold: Float, maxResults: Int
): List<DetectionResult> {
    val anchors = 8400
    require(output.size == 9 * anchors && frameWidth > 0 && frameHeight > 0)
    require(scoreThreshold.isFinite() && scoreThreshold in 0f..1f && maxResults > 0)
    data class Candidate(val left: Double, val top: Double, val right: Double, val bottom: Double,
                         val score: Float, val classId: Int) {
        val area get() = (right-left)*(bottom-top)
    }
    val candidates = ArrayList<Candidate>()
    for (col in 0 until anchors) {
        var classId = 0
        var score = output[4*anchors+col]
        var valid = score.isFinite() && score in 0f..1f
        for (label in 1 until pantographLabels.size) {
            val probability = output[(4+label)*anchors+col]
            valid = valid && probability.isFinite() && probability in 0f..1f
            if (probability > score) { score = probability; classId = label }
        }
        if (!valid || score < scoreThreshold) continue
        // Only coordinates are multiplied by 640. Keep the original class probabilities.
        val cx = output[col].toDouble()*640
        val cy = output[anchors+col].toDouble()*640
        val w = output[2*anchors+col].toDouble()*640
        val h = output[3*anchors+col].toDouble()*640
        if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite() || w <= 0 || h <= 0) continue
        // Clip before NMS, then restore the full frame's aspect ratio. IoU is affine-invariant.
        val left = (cx-w/2).coerceIn(0.0, 640.0)*frameWidth/640
        val top = (cy-h/2).coerceIn(0.0, 640.0)*frameHeight/640
        val right = (cx+w/2).coerceIn(0.0, 640.0)*frameWidth/640
        val bottom = (cy+h/2).coerceIn(0.0, 640.0)*frameHeight/640
        if (right > left && bottom > top) candidates.add(Candidate(left, top, right, bottom, score, classId))
    }
    val selected = ArrayList<Candidate>()
    // Stable global ordering matches numpy's stable argsort, including score ties across classes.
    for (candidate in candidates.sortedByDescending { it.score }) {
        val suppressed = selected.any { previous ->
            if (previous.classId != candidate.classId) false else {
                val intersection = max(0.0, min(previous.right, candidate.right)-max(previous.left, candidate.left)) *
                    max(0.0, min(previous.bottom, candidate.bottom)-max(previous.top, candidate.top))
                intersection / max(previous.area+candidate.area-intersection, 1e-12) > .45
            }
        }
        if (!suppressed) {
            selected.add(candidate)
            if (selected.size == maxResults) break
        }
    }
    return selected.map {
        DetectionResult(Box(it.left.toFloat(), it.top.toFloat(), it.right.toFloat(), it.bottom.toFloat()),
            pantographLabels[it.classId], it.score)
    }
}
