package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * amendment 59 (S12): same numbers as the S12 tests of tests/phone/test_warn_suppress.py. Track = range z0 - closing * t at 10 Hz, lateral
 * position X = x0 + vLat * t; m = 2, window 1 s, min 3 rows, |vLat| < 0.5 m/s; ego 8 m/s.
 */
class S12GateTest {
    private fun feed(g: S12Gate, closing: Double = 20.0, vLat: Double = 0.0, x0: Double = 0.5, z0: Double = 40.0, n: Int = 20, id: Int = 1): Double {
        var t = 0.0
        for (k in 0 until n) {
            t = k * 0.1
            g.observe(id, t, z0 - closing * k / 10.0, x0 + vLat * t)
        }
        return t
    }

    @Test
    fun dividedFastClosingStraightAheadBlocked() {
        val g = S12Gate()
        val t = feed(g)
        assertTrue(g.blockOnset(1, t, 8.0, divided = true, wayId = 42L))     // closing 20 > 8 + 2, vLat 0
        val b = g.lastBlock!!
        assertEquals(1, b.trackId)
        assertEquals(20.0, b.closingMps, 1e-6)
        assertEquals(0.0, b.vLatMps, 1e-9)
        assertEquals(42L, b.wayId)
    }

    @Test
    fun notDividedKept() {
        val g = S12Gate()
        val t = feed(g)
        assertFalse(g.blockOnset(1, t, 8.0, divided = false))
        assertNull(g.lastBlock)
    }

    @Test
    fun slowClosingKept() {
        val g = S12Gate()
        val t = feed(g, closing = 9.0, z0 = 30.0)
        assertFalse(g.blockOnset(1, t, 8.0, divided = true))         // 9 < 8 + 2
        assertTrue(S12Gate(m = 0.5).also { feed(it, closing = 9.0, z0 = 30.0) }.blockOnset(1, 1.9, 8.0, divided = true))   // 9 > 8 + 0.5
    }

    @Test
    fun lateralMovementKept() {
        val g = S12Gate()
        val t = feed(g, vLat = 0.6)
        assertFalse(g.blockOnset(1, t, 8.0, divided = true))         // |vLat| 0.6 >= 0.5: a cut-in
        val h = S12Gate()
        val t2 = feed(h, vLat = -0.4)
        assertTrue(h.blockOnset(1, t2, 8.0, divided = true))         // |vLat| 0.4 < 0.5 (either direction)
        assertEquals(-0.4, h.lastBlock!!.vLatMps, 1e-6)
    }

    @Test
    fun egoNanOrUnknownKept() {
        val g = S12Gate()
        val t = feed(g)
        assertFalse(g.blockOnset(1, t, Double.NaN, divided = true))
        assertFalse(g.blockOnset(1, t, null, divided = true))
        assertTrue(g.blockOnset(1, t, 8.0, divided = true))
    }

    @Test
    fun tooFewRowsOrLateralValuesKept() {
        val g = S12Gate()
        g.observe(1, 0.0, 40.0, 0.5); g.observe(1, 0.1, 38.0, 0.5)
        assertFalse(g.blockOnset(1, 0.1, 8.0, divided = true))        // 2 rows < 3
        g.observe(1, 0.2, 36.0, 0.5)
        assertTrue(g.blockOnset(1, 0.2, 8.0, divided = true))         // 3 rows
        val h = S12Gate()
        for (k in 0 until 10) h.observe(1, k * 0.1, 40.0 - 2.0 * k, if (k < 2) 0.5 else null)
        assertFalse(h.blockOnset(1, 0.9, 8.0, divided = true))        // X known in 2 rows only: no lateral slope
        assertFalse(S12Gate().blockOnset(9, 1.0, 8.0, divided = true))   // unknown track
    }

    @Test
    fun windowKeepsOnlyTheLastSecond() {
        val g = S12Gate()
        for (k in 0 until 20) g.observe(1, k * 0.1, 40.0 - 0.5 * k, 0.5)
        for (k in 20 until 30) g.observe(1, k * 0.1, 30.0 - 25.0 * (k - 20) / 10.0, 0.5)
        assertTrue(g.blockOnset(1, 2.9, 8.0, divided = true))
        assertEquals(24.09090909090909, g.lastBlock!!.closingMps, 1e-6)     // rows 1.9 .. 2.9 s, as the S9 window test
    }

    @Test
    fun missingRangesAreSkippedInTheFit() {
        val g = S12Gate()
        for (k in 0 until 10) g.observe(1, k * 0.1, if (k % 2 == 0) 40.0 - 2.0 * k else null, 0.5)
        assertTrue(g.blockOnset(1, 0.9, 8.0, divided = true))
        assertNotNull(g.lastBlock)
        assertEquals(20.0, g.lastBlock!!.closingMps, 1e-6)
    }

    /** The pipeline asks only for a NEW onset (previous lead level 0, a blocked onset counts as 0): the next frame of the same warning is asked again. */
    @Test
    fun blockedOnsetFiresAgainAndPassesOnceTheRoadIsNotDivided() {
        val g = S12Gate()
        var prev = 0
        val blocked = ArrayList<Boolean>()
        for (k in 0 until 25) {
            val t = k * 0.1
            g.observe(1, t, 60.0 - 20.0 * t, 0.5)
            if (k < 10) continue                                          // the warning (raw level 1) starts at frame 10
            val divided = k < 18                                          // the road stops being divided at frame 18
            if (prev == 0) {
                val b = g.blockOnset(1, t, 8.0, divided)
                blocked.add(b)
                prev = if (b) 0 else 1
            }
        }
        assertEquals(List(8) { true } + false, blocked)                   // 8 blocks (frames 10..17), then the onset passes and stays on
    }

    @Test
    fun resetForgetsTracks() {
        val g = S12Gate()
        val t = feed(g)
        g.reset()
        assertFalse(g.blockOnset(1, t, 8.0, divided = true))
    }
}
