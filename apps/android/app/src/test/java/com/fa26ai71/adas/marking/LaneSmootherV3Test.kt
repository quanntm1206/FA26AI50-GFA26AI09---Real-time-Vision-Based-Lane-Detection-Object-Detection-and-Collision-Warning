package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** lane_smooth=v3 (amendment 4, L2): one test per rule. Image 1000 wide, crop top 0, crop height 100 -> centre 500, y_ref 85. */
class LaneSmootherV3Test {
    private val w = 1000f
    private val top = 0f
    private val ch = 100f

    /** Vertical line at x covering y in [yMin, yMax] (c1 = c2 = 0). */
    private fun vline(x: Double, yMin: Double = 60.0, yMax: Double = 100.0) = LaneCurve(x, 0.0, 0.0, yMin, yMax)

    private fun LaneSmootherV3.at(t: Long, vararg c: LaneCurve) = smoothCurves(c.toList(), t, w, top, ch)

    private val kGain0 = 29.0 / 54.0   // c0 filter after one predict: P = 25 + 4 = 29, R = 25

    @Test
    fun slotsAreAssignedByRankAndSideOfTheCentre() {
        val s = LaneSmootherV3()
        // third curve left of the centre (x = 50) is ignored; output order = ego-L, ego-R, adj-L, adj-R
        val out = s.at(0, vline(900.0), vline(100.0), vline(300.0), vline(50.0), vline(700.0))
        assertEquals(listOf(300.0, 700.0, 100.0, 900.0), out.map { it.c0 })
    }

    @Test
    fun centreXBelongsToTheRightSide() {
        val s = LaneSmootherV3()
        s.at(0, vline(499.5), vline(500.0))
        val out = s.at(100, vline(479.5), vline(520.0))     // ego-L moves -20, ego-R +20 (the slots keep their identity)
        assertEquals(499.5 - 20.0 * kGain0, out[0].c0, 1e-6)
        assertEquals(500.0 + 20.0 * kGain0, out[1].c0, 1e-6)
    }

    @Test
    fun curvesNotCoveringYRefAreIgnoredAndTheSlotIsHeld() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        val held = s.at(100, vline(340.0, 60.0, 80.0))      // y_ref = 85 is outside [60, 80]
        assertEquals(listOf(300.0), held.map { it.c0 })
        val out = s.at(200, vline(340.0))
        assertEquals(300.0 + 40.0 * 33.0 / 58.0, out[0].c0, 1e-6)   // two predict steps without update: P = 33
    }

    @Test
    fun kalmanFiltersAllThreeCoefficients() {
        val s = LaneSmootherV3()
        s.at(0, LaneCurve(300.0, 20.0, 5.0, 80.0, 100.0))
        // x at y_ref differs by 17.96 px (< gate); gains 29/54, 18/34, 10/19 -> exact steps of 29, 9 and 1
        val out = s.at(100, LaneCurve(354.0, 37.0, 6.9, 80.0, 100.0))
        assertEquals(1, out.size)
        assertEquals(329.0, out[0].c0, 1e-6)
        assertEquals(29.0, out[0].c1, 1e-6)
        assertEquals(6.0, out[0].c2, 1e-6)
        val pts = s.smooth(emptyList(), 100, w, top, ch)[0]
        assertEquals(listOf(100f, 90f, 80f), pts.map { it.second })
        assertEquals(298.64, pts[0].first.toDouble(), 1e-3)
        assertEquals(301.0, pts[2].first.toDouble(), 1e-3)
    }

    @Test
    fun processAndMeasurementNoiseAreTheRegisteredConstants() {
        assertEquals(listOf(4.0, 2.0, 1.0), LaneSmootherV3.PROCESS_NOISE.toList())
        assertEquals(listOf(25.0, 16.0, 9.0), LaneSmootherV3.MEASUREMENT_NOISE.toList())
    }

    @Test
    fun oneOutlierIsGatedOutAndTheSlotHeld() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        assertEquals(listOf(300.0), s.at(100, vline(400.0)).map { it.c0 })           // 100 px > gate 60: ignored, slot held
        val out = s.at(200, vline(320.0))                                            // back inside the gate: used (P = 33)
        assertEquals(300.0 + 20.0 * 33.0 / 58.0, out[0].c0, 1e-6)
    }

    @Test
    fun trackSwitchesAfterTwoConsecutiveFarResults() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        assertEquals(listOf(300.0), s.at(100, vline(400.0)).map { it.c0 })
        assertEquals(listOf(405.0), s.at(200, vline(405.0)).map { it.c0 })           // new track, starts at the measurement
        assertEquals(405.0 + 5.0 * kGain0, s.at(300, vline(410.0))[0].c0, 1e-6)      // and it is filtered like any track (P = 25 + 4)
    }

    @Test
    fun farResultsThatDisagreeDoNotSwitch() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        s.at(100, vline(400.0))
        assertEquals(listOf(300.0), s.at(200, vline(480.0)).map { it.c0 })           // 80 px from the pending 400: only remembered
        assertEquals(listOf(485.0), s.at(300, vline(485.0)).map { it.c0 })           // 5 px from the pending 480: switch
    }

    @Test
    fun aResultWithoutMeasurementBreaksTheTwoInARow() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        s.at(100, vline(400.0))
        s.at(200)                                                                    // no lane: pending forgotten
        assertEquals(listOf(300.0), s.at(300, vline(405.0)).map { it.c0 })           // far again, but not consecutive: held
    }

    @Test
    fun shrinkIsRateLimited() {
        val s = LaneSmootherV3()
        assertEquals(60.0, s.at(0, vline(300.0, 60.0))[0].yMin, 1e-6)
        assertEquals(66.0, s.at(100, vline(300.0, 80.0))[0].yMin, 1e-4)              // 60 + 0.3 * (80 - 60), not 80
        assertEquals(70.2, s.at(200, vline(300.0, 80.0))[0].yMin, 1e-4)              // 66 + 0.3 * 14
        val ys = s.smooth(emptyList(), 200, w, top, ch)[0].map { it.second.toDouble() }
        assertEquals(4, ys.size)
        assertEquals(listOf(100.0, 90.0, 80.0), ys.take(3))
        assertEquals(70.2, ys[3], 1e-3)
    }

    @Test
    fun growthIsRateLimited() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0, 80.0))
        assertEquals(74.0, s.at(100, vline(300.0, 60.0))[0].yMin, 1e-4)              // 80 + 0.3 * (60 - 80)
        assertEquals(69.8, s.at(200, vline(300.0, 60.0))[0].yMin, 1e-4)              // 74 + 0.3 * (60 - 74)
    }

    @Test
    fun shrinkAndGrowRatesAreIndependent() {
        val s = LaneSmootherV3(growRate = 1f, shrinkRate = 0.5f)
        s.at(0, vline(300.0, 60.0))
        assertEquals(70.0, s.at(100, vline(300.0, 80.0))[0].yMin, 1e-4)             // shrink at 0.5
        assertEquals(50.0, s.at(200, vline(300.0, 50.0))[0].yMin, 1e-4)             // grow at 1
    }

    @Test
    fun holdUpTo400msInclusiveThenDropAndRestart() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        assertEquals(listOf(300.0), s.at(300).map { it.c0 })
        assertEquals(listOf(300.0), s.at(400).map { it.c0 })                          // 400 ms is still held
        assertTrue(s.at(401).isEmpty())                                               // dropped
        assertEquals(listOf(310.0), s.at(500, vline(310.0)).map { it.c0 })           // a new track, not blended with the old one
    }

    @Test
    fun noDuplicatesWhenALaneJumps() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        assertEquals(1, s.at(100, vline(380.0)).size)          // outlier: the held lane only, the new one is not drawn yet
        assertEquals(listOf(382.0), s.at(200, vline(382.0)).map { it.c0 })           // the held lane is replaced, not drawn twice
        assertEquals(1, s.at(300).size)
    }

    @Test
    fun otherSideKeepsItsStateWhenOneSideIsMissing() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0), vline(700.0))
        assertEquals(listOf(300.0, 700.0), s.at(100, vline(700.0)).map { it.c0 })    // ego-L held
        val out = s.at(200, vline(305.0), vline(705.0))
        assertEquals(300.0 + 5.0 * 33.0 / 58.0, out[0].c0, 1e-6)                      // P = 25 + 4 + 4
        assertEquals(700.0 + 5.0 * 941.0 / 2291.0, out[1].c0, 1e-6)                   // P = 25 * 29 / 54 + 4 after one update
    }

    @Test
    fun sampledOutputIsOneLanePerSlotAtMostFour() {
        val s = LaneSmootherV3()
        val out = s.smooth(listOf(vline(100.0), vline(200.0), vline(300.0), vline(600.0), vline(700.0), vline(800.0)), 0, w, top, ch)
        assertEquals(4, out.size)
        assertTrue(out.all { ln -> ln.size == 5 && ln.zipWithNext().all { (a, b) -> b.second < a.second } })
    }

    @Test
    fun resetForgetsEverything() {
        val s = LaneSmootherV3()
        s.at(0, vline(300.0))
        s.reset()
        assertTrue(s.at(100).isEmpty())
        assertEquals(listOf(340.0), s.at(200, vline(340.0)).map { it.c0 })
    }
}
