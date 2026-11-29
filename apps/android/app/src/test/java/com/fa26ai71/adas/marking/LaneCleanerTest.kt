package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class LaneCleanerTest {
    /** Row anchors as the decoder: y from 590 up in 4.5 px steps. */
    private fun lane(f: (Double) -> Double, n: Int, jag: Double = 0.0) =
        (0 until n).map { i -> val y = 590.0 - 4.5 * i; (f(y) + (if (i % 2 == 0) jag else -jag)) to y }

    @Test
    fun straightLaneIsKeptAndJaggedLaneSmoothed() {
        val line = { y: Double -> 800.0 + 1.5 * (590.0 - y) }
        val out = LaneCleaner.clean(listOf(lane(line, 40, jag = 6.0)))
        assertEquals(1, out.size)
        assertEquals(40, out[0].size)
        assertTrue(out[0].all { (x, y) -> abs(x - line(y)) < 1.5 })   // zig-zag of +-6 px removed
    }

    @Test
    fun barAtTheTopIsDropped() {
        // 30 rows on the dashed line, then 8 rows sweeping 5 px of x per px of y towards the right line (the bar)
        val base = lane({ y -> 900.0 + 1.7 * (590.0 - y) }, 30)
        val topY = base.last().second
        val bar = (1..8).map { k -> base.last().first + 5.0 * 4.5 * k to topY - 4.5 * k }
        val out = LaneCleaner.clean(listOf(base + bar))
        // v3 (far tolerance): at most the first bar point (14.85 px off) survives, the bar itself is gone
        assertTrue(out[0].size in 30..31)
        assertTrue(out[0].all { (x, y) -> abs(x - (900.0 + 1.7 * (590.0 - y))) < 16.0 })
    }

    @Test
    fun farPointsWithinGrowingToleranceAreKept() {
        // 60 rows; the 20 farthest rows (y < 360) are noisy +-10 px (> 12 px total spread at the bottom limit, < far limit)
        val line = { y: Double -> 800.0 + 1.5 * (590.0 - y) }
        val l = (0 until 60).map { i -> val y = 590.0 - 4.5 * i; (line(y) + if (i >= 40) (if (i % 2 == 0) 10.0 else -10.0) else 0.0) to y }
        val out = LaneCleaner.clean(listOf(l))
        assertEquals(60, out[0].size)
    }

    @Test
    fun nearlyFlatSideLaneKept() {
        val l = lane({ y -> 300.0 - 5.1 * (590.0 - y) }, 30)
        assertEquals(30, LaneCleaner.clean(listOf(l))[0].size)
    }

    @Test
    fun toleranceGrowsWithDistance() {
        assertEquals(12.0, LaneCleaner.tol(590.0, 12.0), 1e-9)
        assertEquals(18.0, LaneCleaner.tol(270.0, 12.0), 1e-9)
        assertEquals(18.0, LaneCleaner.tol(100.0, 12.0), 1e-9)
    }

    @Test
    fun gentleCurveIsKept() {
        val curve = { y: Double -> 700.0 + 0.004 * (590.0 - y) * (590.0 - y) + 0.5 * (590.0 - y) }
        val l = lane(curve, 60)
        val out = LaneCleaner.clean(listOf(l))
        assertEquals(60, out[0].size)
        assertTrue(out[0].all { (x, y) -> abs(x - curve(y)) < 1.0 })
    }

    @Test
    fun shortLanesPassAndImageScaleRoundTrips() {
        val two = listOf(100.0 to 590.0, 120.0 to 585.5)
        assertEquals(listOf(two), LaneCleaner.clean(listOf(two)))
        val sx = 1920.0 / 1640.0; val sy = 896.0 / 590.0
        val l = lane({ y -> 800.0 + 1.5 * (590.0 - y) }, 20)
        val img = listOf(l.map { (x, y) -> (x * sx).toFloat() to (y * sy + 184.0).toFloat() })
        val out = LaneCleaner.cleanImage(img, sx, sy, 0.0, 184.0)
        assertEquals(20, out[0].size)
        assertTrue(out[0].zip(img[0]).all { (a, b) -> abs(a.first - b.first) < 0.5 && abs(a.second - b.second) < 0.01 })
    }
}
