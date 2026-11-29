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

    /** BDD frame 1280x720 into the E5 input 960x544: scale 0.75, 960x540 image, 2 px pad top and bottom. */
    @Test
    fun nonSquareLetterboxMeta() {
        val m = YoloDecode.letterboxMeta(1280, 720, 960, 544)
        assertEquals(0.75f, m.scale, 1e-6f)
        assertEquals(0f, m.padX, 1e-6f)
        assertEquals(2f, m.padY, 1e-6f)
        assertEquals(960, m.inputW)
        assertEquals(544, m.inputH)
        val sq = YoloDecode.letterboxMeta(640, 480, 320)
        assertEquals(320, sq.inputW)
        assertEquals(320, sq.inputH)
    }

    /** Ultralytics TFLite output is normalised by input W/H; after scaling, a box decodes back to source pixels. */
    @Test
    fun tfliteNormalisedBoxDecodesToSourcePixels() {
        val numAnchors = 2
        val out = FloatArray((4 + 2) * numAnchors)
        // box centred at input (480, 272), 96 x 54 px -> source (640, 360), 128 x 72 px
        out[0] = 0.5f; out[numAnchors] = 0.5f; out[2 * numAnchors] = 0.1f; out[3 * numAnchors] = 54f / 544f
        out[4 * numAnchors] = 0.9f
        TfliteYoloDetector.scaleBoxChannels(out, numAnchors, 960, 544)
        val meta = YoloDecode.letterboxMeta(1280, 720, 960, 544)
        val boxes = YoloDecode.decodeAndNms(out, 2, numAnchors, listOf("car", "truck"), meta, 0.3f, 0.5f)
        assertEquals(1, boxes.size)
        val b = boxes[0]
        assertEquals(576f, b.x1, 1e-2f)
        assertEquals(704f, b.x2, 1e-2f)
        assertEquals(324f, b.y1, 1e-2f)
        assertEquals(396f, b.y2, 1e-2f)
    }
}
