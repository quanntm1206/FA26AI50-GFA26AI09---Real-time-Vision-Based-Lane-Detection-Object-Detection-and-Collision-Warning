package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** addendum_80i: the assumed A73 wheel-path calibration used by an interactive replay. */
class A73AssumedCalTest {
    private val cal = A73AssumedCal.result()

    @Test fun vanishingPointIsTheMedianA73Horizon() {
        assertEquals(1046.1f, cal.vpX, 1e-3f)
        assertEquals(485.2f, cal.vpY, 1e-3f)
        assertEquals(1920, cal.imageW)
        assertEquals(1080, cal.imageH)
    }

    @Test fun wheelPointsAreHalfOfA18mCarAtTheBottomRow() {
        val half = 0.9 * (1080 - 485.2) / 1.31
        assertEquals(1046.1 - half, cal.xLeft.toDouble(), 0.01)
        assertEquals(1046.1 + half, cal.xRight.toDouble(), 0.01)
    }

    @Test fun widthPassesTheCalibrationCheck() {
        val w = cal.xRight - cal.xLeft
        assertTrue(cal.xLeft < cal.xRight)
        assertTrue(w >= 0.25f * cal.imageW && w <= 0.9f * cal.imageW)
    }

    @Test fun scalesWithTheFrame() {
        val s = cal.scaledTo(960, 540)
        assertEquals(cal.vpX / 2, s.vpX, 1e-3f)
        assertEquals(cal.xRight / 2, s.xRight, 1e-3f)
    }
}
