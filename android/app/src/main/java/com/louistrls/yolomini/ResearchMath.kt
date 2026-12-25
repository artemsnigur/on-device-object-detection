package com.louistrls.yolomini

internal data class ResearchBlock(val index: Int, val model: String, val pass: Int, val position: Int)

/** Six even-order Williams rows balance position and immediate within-row carryover. */
internal fun researchSchedule(keys: List<String>): List<ResearchBlock> {
    require(keys.size == 6 && keys.toSet().size == 6)
    val base = listOf(0, 1, 5, 2, 4, 3)
    return (0 until 6).flatMap { row ->
        base.mapIndexed { position, item -> ResearchBlock(row * 6 + position + 1, keys[(item + row) % 6], row + 1, position + 1) }
    }
}

internal fun researchPercentile(values: List<Double>, probability: Double): Double {
    require(values.isNotEmpty() && probability in 0.0..1.0 && values.all { it.isFinite() && it > 0 })
    val sorted = values.sorted()
    val at = (sorted.size - 1) * probability
    val low = at.toInt()
    val fraction = at - low
    return sorted[low] + (sorted[minOf(low + 1, sorted.lastIndex)] - sorted[low]) * fraction
}

internal fun researchSafeName(name: String): Boolean =
    name.matches(Regex("[A-Za-z0-9_.-]+")) && !name.contains("..") && name.length <= 160
