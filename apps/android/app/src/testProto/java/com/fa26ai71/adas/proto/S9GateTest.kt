package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * amendment 49 (S9): the same numbers as the S9 tests of tests/phone/test_warn_suppress.py. Track = range z0 - closing * t at 10 Hz,
 * lateral position X constant; m = 9, hw = 1, window 1 s, min 3 rows; ego 8 m/s.
 */
class S9GateTest {
    private fun feed(g: S9Gate, x: Double, closing: Double = 20.0, z0: Double = 40.0, n: Int = 20, id: Int = 1): Double {
        var t = 0.0
        for (k in 0 until n) {
            t = k * 0.1
            g.observe(id, t, z0 - closing * k / 10.0, x)
        }
        return t
    }

    @Test
    fun oncomingLeftBlocked() {
        val g = S9Gate()
        val t = feed(g, -3.0)
        assertTrue(g.blockOnset(1, t, 8.0))                      // closing 20 > 8 + 9 and X = -3 < -1
        val b = g.lastBlock!!
        assertEquals(1, b.trackId)
        assertEquals(20.0, b.closingMps, 1e-6)
        assertEquals(-3.0, b.xMedM, 1e-9)
    }

    @Test
    fun rightSideKept() {
        val g = S9Gate()
        val t = feed(g, 3.0)
        assertFalse(g.blockOnset(1, t, 8.0))
        assertNull(g.lastBlock)
    }

    @Test
    fun sameDirectionLeadKept() {
        val g = S9Gate()
        val t = feed(g, -3.0, closing = 5.0, z0 = 14.0, n = 25)
        assertFalse(g.blockOnset(1, t, 8.0))                     // 5 < 8 + 9
    }

    @Test
    fun tooFewRowsKept() {
        val g = S9Gate()
        g.observe(1, 0.0, 40.0, -3.0); g.observe(1, 0.1, 38.0, -3.0)
        assertFalse(g.blockOnset(1, 0.1, 8.0))                   // 2 rows < 3
        g.observe(1, 0.2, 36.0, -3.0)
        assertTrue(g.blockOnset(1, 0.2, 8.0))                    // 3 rows
        assertFalse(S9Gate(minRows = 4).also { it.observe(1, 0.0, 40.0, -3.0); it.observe(1, 0.1, 38.0, -3.0); it.observe(1, 0.2, 36.0, -3.0) }
            .blockOnset(1, 0.2, 8.0))
    }

    @Test
    fun tooFewLateralValuesKept() {
        val g = S9Gate()
        for (k in 0 until 10) g.observe(1, k * 0.1, 40.0 - 2.0 * k, if (k < 2) -3.0 else null)
        assertFalse(g.blockOnset(1, 0.9, 8.0))
    }

    @Test
    fun egoNanOrUnknownKept() {
        val g = S9Gate()
        val t = feed(g, -3.0)
        assertFalse(g.blockOnset(1, t, Double.NaN))
        assertFalse(g.blockOnset(1, t, null))
        assertTrue(g.blockOnset(1, t, 8.0))
    }

    @Test
    fun windowKeepsOnlyTheLastSecond() {
        val g = S9Gate()
        // 2 s of a slowly closing track, then 3 fast rows: only the rows within 1 s count
        for (k in 0 until 20) g.observe(1, k * 0.1, 40.0 - 0.5 * k, -3.0)
        for (k in 20 until 30) g.observe(1, k * 0.1, 30.0 - 25.0 * (k - 20) / 10.0, -3.0)
        assertTrue(g.blockOnset(1, 2.9, 8.0))
        // window is inclusive like warn_rules_replay.py (t >= t_now - 1.0 s): rows 1.9 .. 2.9 s (11 rows, the 1.9 s row is a slow one)
        assertEquals(24.09090909090909, g.lastBlock!!.closingMps, 1e-6)
    }

    @Test
    fun tracksAreIndependentAndPruned() {
        val g = S9Gate()
        feed(g, -3.0, id = 1)
        // feed() ends track 1 at 1.9 s; track 2 starts at 3.0 s: track 1 not seen for 1.1 s > 1 s (window inclusive) -> dropped
        for (k in 0 until 10) g.observe(2, 3.0 + k * 0.1, 40.0, 3.0)
        assertFalse(g.blockOnset(1, 3.0, 8.0))
        assertFalse(g.blockOnset(2, 3.9, 8.0))
    }

    @Test
    fun missingRangesAreSkippedInTheFit() {
        val g = S9Gate()
        for (k in 0 until 10) g.observe(1, k * 0.1, if (k % 2 == 0) 40.0 - 2.0 * k else null, -3.0)
        assertTrue(g.blockOnset(1, 0.9, 8.0))
        assertNotNull(g.lastBlock)
        assertEquals(20.0, g.lastBlock!!.closingMps, 1e-6)
    }
}
