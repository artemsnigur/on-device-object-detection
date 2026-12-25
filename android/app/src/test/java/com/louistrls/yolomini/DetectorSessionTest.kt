package com.louistrls.yolomini

import android.graphics.Bitmap
import org.junit.Assert.*
import org.junit.Test

class DetectorSessionTest {
    private class FakeDetector : FrameDetector {
        var closes = 0
        override fun detect(bitmap: Bitmap) = emptyList<DetectionResult>()
        override fun close() { closes++ }
    }

    @Test
    fun switchingClosesEachReplacedDetectorAndShutdownIsIdempotent() {
        val created = mutableListOf<FakeDetector>()
        val session = DetectorSession { FakeDetector().also(created::add) }
        session.select(DetectionModel.YOLO)
        session.select(DetectionModel.YOLO)
        assertEquals(1, created.size)
        session.select(DetectionModel.MOBILE_NET)
        assertEquals(1, created[0].closes)
        assertEquals(0, created[1].closes)
        session.select(DetectionModel.YOLO26N)
        assertEquals(1, created[1].closes)
        session.select(DetectionModel.YOLO11N)
        assertEquals(1, created[2].closes)
        session.select(DetectionModel.YOLO26N_INT8_MIXED)
        assertEquals(1, created[3].closes)
        session.select(DetectionModel.YOLO)
        assertEquals(1, created[4].closes)
        session.close()
        session.close()
        assertEquals(listOf(1, 1, 1, 1, 1, 1), created.map { it.closes })
        assertNull(session.model)
        assertThrows(IllegalStateException::class.java) { session.select(DetectionModel.YOLO) }
    }

    @Test
    fun failedLoadKeepsPreviousModelOpen() {
        val yolo = FakeDetector()
        val session = DetectorSession {
            if (it == DetectionModel.MOBILE_NET) error("Invalid model metadata") else yolo
        }
        session.select(DetectionModel.YOLO)
        assertThrows(IllegalStateException::class.java) { session.select(DetectionModel.MOBILE_NET) }
        assertEquals(DetectionModel.YOLO, session.model)
        assertEquals(0, yolo.closes)
        session.close()
        assertEquals(1, yolo.closes)
    }
}
