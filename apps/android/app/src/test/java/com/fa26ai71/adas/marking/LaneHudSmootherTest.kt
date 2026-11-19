package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** LaneHudSmoother (amendment 5, HS): hand-made lanes; the shared fixtures are in LaneMirrorFixtureTest. */
class LaneHudSmootherTest {
    private val w = 1000f
    private val top = 300f
    private val ch = 300f          // y_ref = 300 + 0.85 * 300 = 555

    private fun vline(x: Double, yMax: Int = 600, yMin: Int = 500): List<Pair<Float, Float>> =
        (yMax downTo yMin step 20).map { x.toFloat() to it.toFloat() }

    private fun LaneHudSmoother.at(t: Long, vararg lanes: List<Pair<Float, Float>>) = smooth(lanes.toList(), t, w, top, ch)

    private fun xs(lane: List<Pair<Float, Float>>) = lane.map { it.first.toDouble() }

    @Test
    fun constantsAreTheRegisteredOnes() {
        assertEquals(0.5, LaneHudSmoother.MIN_CUTOFF_HZ, 0.0)
        assertEquals(0.02, LaneHudSmoother.BETA, 0.0)
        assertEquals(1.0, LaneHudSmoother.D_CUTOFF_HZ, 0.0)
        assertEquals(120.0, LaneHudSmoother.RESET_PX, 0.0)
        assertEquals(400L, LaneHudSmoother.DROP_MS)
        assertEquals(8, LaneHudSmoother.LEVELS)
        assertEquals(0.85, LaneHudSmoother.Y_REF_FRAC, 0.0)
    }

    @Test
    fun constantLaneStaysAndIsSampledAtEightLevels() {
        val s = LaneHudSmoother()
        for (k in 0 until 6) {
            val out = s.at(k * 33L, vline(300.0))
            assertEquals(1, out.size)
            assertEquals(8, out[0].size)
            for (x in xs(out[0])) assertEquals(300.0, x, 1e-3)
            assertEquals(600.0, out[0].first().second.toDouble(), 1e-3)
            assertEquals(500.0, out[0].last().second.toDouble(), 1e-3)
            assertTrue(out[0].zipWithNext().all { (p, q) -> q.second < p.second })     // near -> far
        }
    }

    @Test
    fun slantedLineIsReproducedAtTheFirstFrame() {
        val line = (600 downTo 400 step 20).map { (200.0 + 0.5 * (600 - it)).toFloat() to it.toFloat() }
        val out = LaneHudSmoother().smooth(listOf(line), 0L, w, top, ch)[0]
        assertEquals(8, out.size)
        for ((x, y) in out) assertEquals(200.0 + 0.5 * (600 - y.toDouble()), x.toDouble(), 1e-2)
        assertEquals(400.0, out.last().second.toDouble(), 1e-3)
    }

    @Test
    fun stepConvergesWithoutOvershoot() {
        val s = LaneHudSmoother()
        for (k in 0 until 3) s.at(k * 33L, vline(300.0))
        // first frame of x = 350: 1 Euro with dt 0.033 s, speed 1515 px/s -> cutoff 5.7 Hz, alpha 0.542: 300 + 0.542 * 50 = 327.09
        val first = xs(s.at(99L, vline(350.0))[0])[0]
        assertEquals(327.09, first, 0.5)
        var prevErr = 350.0 - first
        assertTrue(prevErr > 0.0)
        for (k in 4 until 64) {
            val x = xs(s.at(k * 33L, vline(350.0))[0])[0]
            val err = 350.0 - x
            assertTrue("frame $k: no overshoot", err >= -1e-9)
            assertTrue("frame $k: closer than before", err <= prevErr + 1e-9)
            prevErr = err
        }
        assertEquals(350.0, 350.0 - prevErr, 0.5)
    }

    @Test
    fun smallStepIsSmoothedNotReset() {
        val s = LaneHudSmoother()
        for (k in 0 until 3) s.at(k * 33L, vline(300.0))
        val x = xs(s.at(99L, vline(400.0))[0])[0]            // +100 px: alpha 0.693 -> 369.3
        assertEquals(369.3, x, 0.5)
        val y = xs(LaneHudSmoother().also { for (k in 0 until 3) it.at(k * 33L, vline(300.0)) }.at(99L, vline(419.0))[0])[0]
        assertTrue("119 px is smoothed, got $y", y < 419.0 - 10.0)
    }

    @Test
    fun jumpOver120PxResetsAtOnce() {
        val s = LaneHudSmoother()
        for (k in 0 until 3) s.at(k * 33L, vline(300.0))
        for (x in xs(s.at(99L, vline(450.0))[0])) assertEquals(450.0, x, 1e-3)    // +150 px: no slow slide
        for (x in xs(s.at(132L, vline(450.0))[0])) assertEquals(450.0, x, 1e-3)    // and it stays
        val t = LaneHudSmoother()
        for (k in 0 until 3) t.at(k * 33L, vline(300.0))
        for (x in xs(t.at(99L, vline(421.0))[0])) assertEquals(421.0, x, 1e-3)    // 121 px: reset too
    }

    @Test
    fun resetRestartsTheFilterFromTheNewLane() {
        val s = LaneHudSmoother()
        for (k in 0 until 3) s.at(k * 33L, vline(300.0))
        s.at(99L, vline(450.0))
        // after the reset a 10 px move is a small step of a fresh filter, not a continuation of the old one
        val x = xs(s.at(132L, vline(460.0))[0])[0]
        assertTrue("x $x", x > 450.0 && x < 460.0)
    }

    @Test
    fun absentSlotIsHeldUpTo400msThenDropped() {
        val s = LaneHudSmoother()
        val drawn = s.at(0L, vline(300.0))
        assertEquals(1, drawn.size)
        assertEquals(drawn, s.at(100L))                 // held as last drawn
        assertEquals(drawn, s.at(400L))                 // 400 ms after the last lane: still held
        assertTrue(s.at(401L).isEmpty())                // > 400 ms: dropped
        assertTrue(s.at(450L).isEmpty())
        val back = s.at(500L, vline(320.0))             // a new lane starts a fresh slot, drawn as it is
        assertEquals(1, back.size)
        for (x in xs(back[0])) assertEquals(320.0, x, 1e-3)
    }

    @Test
    fun heldTimeCountsFromTheLastLaneNotTheLastCall() {
        val s = LaneHudSmoother()
        s.at(0L, vline(300.0))
        s.at(300L)
        assertTrue(s.at(401L).isEmpty())                // 300 ms of absence did not extend the hold
    }

    @Test
    fun slotsAreEgoThenAdjacentLeftRightAndSurplusLanesAreIgnored() {
        val s = LaneHudSmoother()
        // image centre 500: left of it = 300 (ego-L), 100 (adj-L), 50 (ignored third); right = 700 (ego-R), 900 (adj-R)
        val out = s.at(0L, vline(900.0), vline(50.0), vline(700.0), vline(100.0), vline(300.0))
        assertEquals(4, out.size)
        assertEquals(listOf(300.0, 700.0, 100.0, 900.0), out.map { xs(it)[0] }.map { Math.round(it).toDouble() })
    }

    @Test
    fun laneNotCoveringYRefAndSinglePointLanesAreIgnored() {
        val s = LaneHudSmoother()
        val short = vline(300.0, yMax = 540, yMin = 480)                 // y_ref 555 > 540
        val one = listOf(700f to 560f)
        assertTrue(s.at(0L, short, one).isEmpty())
    }

    @Test
    fun resetForgetsEverySlot() {
        val s = LaneHudSmoother()
        s.at(0L, vline(300.0))
        s.reset()
        assertTrue(s.at(10L).isEmpty())
    }

    @Test
    fun aFrameWithTheSameTimeKeepsTheLastDrawnLane() {
        val s = LaneHudSmoother()
        val a = s.at(100L, vline(300.0))
        val b = s.at(100L, vline(310.0))
        assertEquals(a, b)
    }

    @Test
    fun fitCurveOfConstantLaneIsConstant() {
        val c = LaneHudSmoother.fitCurve(vline(300.0))!!
        assertEquals(300.0, c.c0, 1e-6)
        assertEquals(0.0, c.c1, 1e-6)
        assertEquals(0.0, c.c2, 1e-6)
        assertEquals(500.0, c.yMin, 0.0)
        assertEquals(600.0, c.yMax, 0.0)
        assertNull(LaneHudSmoother.fitCurve(listOf(1f to 2f)))
        assertNotNull(LaneHudSmoother.fitCurve(listOf(1f to 2f, 1f to 3f)))
    }

    @Test
    fun matchIndexFindsTheSmoothedLaneOfADecisionLane() {
        val drawn = LaneHudSmoother().at(0L, vline(300.0), vline(700.0))      // [left, right]
        val decisionRight = vline(712.0)                                       // the raw lane, a bit off the smoothed one
        assertEquals(1, LaneHudSmoother.matchIndex(decisionRight, drawn))
        assertEquals(0, LaneHudSmoother.matchIndex(vline(290.0), drawn))
        assertNull(LaneHudSmoother.matchIndex(vline(500.0), drawn))            // 200 px from both
        assertNull(LaneHudSmoother.matchIndex(vline(300.0, yMax = 400, yMin = 300), drawn))  // no point inside the drawn y range
        assertNull(LaneHudSmoother.matchIndex(vline(300.0), emptyList()))
    }
}
