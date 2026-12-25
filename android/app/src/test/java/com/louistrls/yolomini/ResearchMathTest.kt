package com.louistrls.yolomini

import org.junit.Assert.*
import org.junit.Test

class ResearchMathTest {
    private val keys = listOf("yolo", "mobilenet", "yolo11n", "yolo26n", "mixed", "dynamic")
    @Test fun scheduleBalancesModelsPositionsAndAdjacentPairs() {
        val blocks = researchSchedule(keys)
        assertEquals(36, blocks.size)
        assertEquals((1..36).toList(), blocks.map { it.index })
        for (key in keys) {
            val selected = blocks.filter { it.model == key }
            assertEquals(6, selected.size)
            assertEquals((1..6).toSet(), selected.map { it.position }.toSet())
            assertEquals((1..6).toSet(), selected.map { it.pass }.toSet())
        }
        val pairs = blocks.chunked(6).flatMap { row -> row.zipWithNext().map { it.first.model to it.second.model } }
        assertEquals(30, pairs.size)
        assertEquals(30, pairs.toSet().size)
        assertEquals(2808, blocks.size * 78)
    }
    @Test fun percentileUsesLinearInterpolationAndPreservesSingleValue() {
        assertEquals(2.5, researchPercentile(listOf(4.0, 1.0, 3.0, 2.0), .5), 1e-12)
        assertEquals(3.85, researchPercentile(listOf(1.0, 2.0, 3.0, 4.0), .95), 1e-12)
        assertEquals(7.0, researchPercentile(listOf(7.0), .95), 1e-12)
    }
    @Test fun rejectsUnsafeExportPaths() {
        assertTrue(researchSafeName("run_20261027.zip"))
        for (name in listOf("../file", "a/b", "a\\b", "..", "a..zip", "")) assertFalse(name, researchSafeName(name))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsInvalidTimes() {
        researchPercentile(listOf(1.0, Double.NaN), .5)
    }
}
