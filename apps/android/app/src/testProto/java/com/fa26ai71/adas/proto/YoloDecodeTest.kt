package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class YoloDecodeTest {
    @Test
    fun syntheticTensorNmsAndLetterboxInverse() {
        val names = listOf("car", "truck")
        val numClasses = 2
        val numAnchors = 4
        val channels = 4 + numClasses
        val out = FloatArray(channels * numAnchors)
        val meta = YoloDecode.letterboxMeta(640, 480, 320)
        val i = 0
        out[0 * numAnchors + i] = 160f
        out[1 * numAnchors + i] = 160f
        out[2 * numAnchors + i] = 40f
        out[3 * numAnchors + i] = 40f
        out[4 * numAnchors + i] = 0.9f
        out[5 * numAnchors + i] = 0.1f
        val j = 1
        out[0 * numAnchors + j] = 162f
        out[1 * numAnchors + j] = 162f
        out[2 * numAnchors + j] = 40f
        out[3 * numAnchors + j] = 40f
        out[4 * numAnchors + j] = 0.8f
        out[5 * numAnchors + j] = 0.1f
        val k = 2
        out[0 * numAnchors + k] = 50f
        out[1 * numAnchors + k] = 50f
        out[2 * numAnchors + k] = 10f
        out[3 * numAnchors + k] = 10f
        out[4 * numAnchors + k] = 0.1f
        out[5 * numAnchors + k] = 0.05f
        val boxes = YoloDecode.decodeAndNms(out, numClasses, numAnchors, names, meta)
        assertEquals(1, boxes.size)
        assertEquals("car", boxes[0].className)
        assertTrue(boxes[0].cx in 200f..440f)
        assertTrue(boxes[0].cy in 150f..330f)
    }
}
