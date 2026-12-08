package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CameraOpticsTest {
    /** The values the A73 reports (dumpsys media.camera): 5.06 mm, 7.6 x 5.7 mm, 4000 x 3000. */
    private val a73 = CameraOptics.of(5.06f, 7.6f, 5.7f, 4000, 3000, 4000, 3000)!!

    @Test
    fun theA73DataGivesTheConstantTheAppAlreadyUsed() {
        assertEquals(RangeSizePrior.fyForFrameWidth(1280), a73.fyFor(1280, 720)!!, 0.05)
        assertEquals(RangeSizePrior.fyForFrameWidth(1920), a73.fyFor(1920, 1080)!!, 0.1)
    }

    @Test
    fun anotherSensorGivesAnotherFocalLength() {
        // 5.4 mm lens, 6.4 x 4.8 mm sensor, 8000 x 6000: 6750 px on the array, x 1280 / 8000
        val other = CameraOptics.of(5.4f, 6.4f, 4.8f, 8000, 6000, 8000, 6000)!!
        assertEquals(1080.0, other.fyFor(1280, 720)!!, 0.1)
        assertEquals("portrait numbers are the same camera", 1080.0,
            CameraOptics.of(5.4f, 4.8f, 6.4f, 6000, 8000, 6000, 8000)!!.fyFor(720, 1280)!!, 0.1)
    }

    @Test
    fun aSensorWiderThanTheStreamIsScaledByItsHeight() {
        // 2:1 sensor, 16:9 stream: the height fills first, the sides are cut
        val wide = CameraOptics.of(5.0f, 8.0f, 4.0f, 4000, 2000, 4000, 2000)!!
        assertEquals(2500.0 * 720 / 2000, wide.fyFor(1280, 720)!!, 0.1)
    }

    @Test
    fun missingOrImpossibleDataGivesNothing() {
        assertNull(CameraOptics.of(null, 7.6f, 5.7f, 4000, 3000, 4000, 3000))
        assertNull(CameraOptics.of(5.06f, 0f, 0f, 4000, 3000, 4000, 3000))
        assertNull("a 4 degree view is not a phone's main camera", CameraOptics.of(100f, 7.6f, 5.7f, 4000, 3000, 4000, 3000)!!.fyFor(1280, 720))
        assertEquals("active array missing: the pixel array", a73, CameraOptics.of(5.06f, 7.6f, 5.7f, 4000, 3000, null, null))
    }
}
