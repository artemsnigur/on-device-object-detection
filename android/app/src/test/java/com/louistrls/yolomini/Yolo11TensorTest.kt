package com.louistrls.yolomini

import org.junit.Assert.*
import org.junit.Test

class Yolo11TensorTest {
    private fun tensor(vararg rows: FloatArray): FloatArray {
        val raw = FloatArray(9*8400)
        for ((candidate, row) in rows.withIndex()) {
            for (channel in 0..3) raw[channel*8400+candidate] = row[channel]
            raw[(4+row[5].toInt())*8400+candidate] = row[4]
        }
        return raw
    }

    @Test fun normalizedCoordinatesScaleToEachFrameButProbabilitiesStayUnscaled() {
        val raw = tensor(floatArrayOf(.5f,.5f,.5f,.5f,.8f,1f))
        for ((w,h) in listOf(1280 to 720,720 to 1280,640 to 640)) {
            val result = decodeYolo11Output(raw,w,h,.20f,100).single()
            assertEquals(Box(w/4f,h/4f,w*3/4f,h*3/4f),result.boundingBox)
            assertEquals(.8f,result.score,0f)
            assertEquals("GROUND CONNECTOR",result.className)
        }
    }

    @Test fun nmsIsClassAwareAndOnlyTheBestClassOfEachCandidateIsEmitted() {
        val raw = tensor(floatArrayOf(.5f,.5f,.5f,.5f,.9f,2f),
            floatArrayOf(.5f,.5f,.5f,.5f,.8f,2f),floatArrayOf(.5f,.5f,.5f,.5f,.7f,3f))
        raw[5*8400] = .85f // A second class on the first candidate must not become a second result.
        val results = decodeYolo11Output(raw,640,640,.2f,100)
        assertEquals(listOf("PANTOGRAPH BRUSHES","PANTOGRAPH STRUCTURE"),results.map { it.className })
        assertEquals(listOf(.9f,.7f),results.map { it.score })
    }

    @Test fun clippingHappensBeforeNms() {
        val raw = tensor(floatArrayOf(-.5f,.5f,2f,.5f,.9f,0f),floatArrayOf(.25f,.5f,.5f,.5f,.8f,0f))
        val result = decodeYolo11Output(raw,640,640,.2f,100).single()
        assertEquals(Box(0f,160f,320f,480f),result.boundingBox)
        assertEquals(.9f,result.score,0f)
    }

    @Test fun scoreTiesKeepCandidateOrderAndLimitsApplyAfterNms() {
        val raw = tensor(floatArrayOf(.2f,.5f,.1f,.1f,.2f,4f),floatArrayOf(.5f,.5f,.1f,.1f,.9f,3f),
            floatArrayOf(.8f,.5f,.1f,.1f,.9f,0f),floatArrayOf(.9f,.5f,-.1f,.1f,1f,2f))
        val results = decodeYolo11Output(raw,640,640,.2f,2)
        assertEquals(listOf("PANTOGRAPH STRUCTURE","CLEANED BRUSHES"),results.map { it.className })
        assertEquals(3,decodeYolo11Output(raw,640,640,.2f,100).size)
    }
}
