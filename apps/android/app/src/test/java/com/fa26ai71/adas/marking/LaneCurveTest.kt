package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** LaneCurve (amendment 4, L1) and the cleaner's curve output. */
class LaneCurveTest {
    private val quad = LaneCurve(300.0, 20.0, 5.0, 60.0, 100.0)

    @Test
    fun xOfKnownQuadratic() {
        assertEquals(300.0, quad.x(430.0), 1e-9)                 // t = 0
        assertEquals(288.45, quad.x(100.0), 1e-9)                // t = -3.3: 300 - 66 + 5 * 10.89
        assertEquals(294.45, quad.x(60.0), 1e-9)                 // t = -3.7: 300 - 74 + 5 * 13.69
        assertEquals(300.0 + 20.0 * 1.5 + 5.0 * 2.25, quad.x(580.0), 1e-9)
    }

    @Test
    fun sampleCountAndOrder() {
        val s = quad.sample()
        assertEquals(listOf(100f, 90f, 80f, 70f, 60f), s.map { it.second })      // from yMax up to yMin, 10 px apart
        val expectedX = listOf(288.45, 289.8, 291.25, 292.8, 294.45)
        for (i in expectedX.indices) assertEquals(expectedX[i], s[i].first.toDouble(), 1e-3)
        assertTrue(s.zipWithNext().all { (a, b) -> b.second < a.second })
    }

    @Test
    fun lastPointIsYMinWhenOffTheGrid() {
        val s = LaneCurve(500.0, 10.0, 0.0, 60.0, 100.0).sample(25f)
        assertEquals(listOf(100f, 75f, 60f), s.map { it.second })
        assertEquals(467.0f, s[0].first, 1e-3f)                  // t = -3.3
        assertEquals(463.0f, s[2].first, 1e-3f)                  // t = -3.7
        assertEquals(listOf(100f, 90f, 80f, 74f), LaneCurve(0.0, 0.0, 0.0, 74.0, 100.0).sample().map { it.second })
    }

    @Test
    fun degenerateRanges() {
        assertEquals(listOf(100.0f to 85f), LaneCurve(100.0, 0.0, 0.0, 85.0, 85.0).sample())
        assertTrue(LaneCurve(100.0, 0.0, 0.0, 90.0, 85.0).sample().isEmpty())
    }

    @Test(expected = IllegalArgumentException::class)
    fun stepMustBePositive() { quad.sample(0f) }

    @Test
    fun toImageEqualsMappingThePoints() {
        val cu = LaneCurve(800.0, 50.0, -7.0, 280.0, 590.0)
        val sx = 1920.0 / 1640.0; val sy = 690.0 / 590.0; val x0 = 12.0; val y0 = 183.0
        val img = cu.toImage(sx, sy, x0, y0)
        assertEquals(280.0 * sy + y0, img.yMin, 1e-9)
        assertEquals(590.0 * sy + y0, img.yMax, 1e-9)
        for (yCu in listOf(280.0, 333.3, 430.0, 512.5, 590.0)) {
            assertEquals(cu.x(yCu) * sx + x0, img.x(yCu * sy + y0), 1e-6)
        }
    }

    @Test
    fun toImageKnownLine() {
        val cu = LaneCurve(800.0, 50.0, 0.0, 580.0, 590.0)
        val img = cu.toImage(2.0, 1.5, 10.0, 100.0)
        assertEquals(1770.0, img.x(985.0), 1e-6)
        assertEquals(1760.0, img.x(970.0), 1e-6)
        assertEquals(listOf(985f, 975f, 970f), img.sample().map { it.second })
        assertEquals(1763.3333f, img.sample()[1].first, 1e-3f)
    }

    // ---- cleaner

    /** Row anchors as the decoder: y from 590 up in 4.5 px steps. */
    private fun lane(f: (Double) -> Double, n: Int) = (0 until n).map { i -> val y = 590.0 - 4.5 * i; f(y) to y }

    @Test
    fun cleanerCurveRecoversAKnownQuadratic() {
        // x = 700 + 0.004 d^2 + 0.5 d with d = 590 - y; in t = (y - 430) / 100: 882.4 - 178 t + 40 t^2
        val l = lane({ y -> 700.0 + 0.004 * (590.0 - y) * (590.0 - y) + 0.5 * (590.0 - y) }, 60)
        val c = LaneCleaner.curves(listOf(l))
        assertEquals(1, c.size)
        assertEquals(882.4, c[0].c0, 1e-6)
        assertEquals(-178.0, c[0].c1, 1e-6)
        assertEquals(40.0, c[0].c2, 1e-6)
        assertEquals(590.0, c[0].yMax, 1e-9)
        assertEquals(590.0 - 4.5 * 59, c[0].yMin, 1e-9)
    }

    @Test
    fun cleanerCurvesKeepTheSameLanesAsClean() {
        val good = lane({ y -> 800.0 + 1.5 * (590.0 - y) }, 40)
        val single = listOf(100.0 to 590.0)
        val two = listOf(100.0 to 590.0, 120.0 to 585.5)
        val lanes = listOf(good, single, two, good)
        val pts = LaneCleaner.clean(lanes)
        val cur = LaneCleaner.curves(lanes)
        assertEquals(3, pts.size)
        assertEquals(pts.size, cur.size)
        for ((p, c) in pts.zip(cur)) {
            assertEquals(p.maxOf { it.second }, c.yMax, 1e-9)
            assertEquals(p.minOf { it.second }, c.yMin, 1e-9)
            for ((x, y) in p) assertEquals(x, c.x(y), 1e-6)
        }
    }

    @Test
    fun cleanerCurveOfABarLaneFollowsTheLineNotTheBar() {
        val base = lane({ y -> 900.0 + 1.7 * (590.0 - y) }, 30)
        val topY = base.last().second
        val bar = (1..8).map { k -> base.last().first + 5.0 * 4.5 * k to topY - 4.5 * k }
        val c = LaneCleaner.curves(listOf(base + bar))[0]
        assertTrue(c.yMin >= topY - 4.5 - 1e-9)                   // at most the first bar point is kept
        assertTrue(abs(c.x(topY) - (900.0 + 1.7 * (590.0 - topY))) < 6.0)   // a 14.85 px bar point can pull the refit a few px
    }

    @Test
    fun cleanImageCurvesAreInImagePixelsAndMatchCleanImage() {
        val sx = 1920.0 / 1640.0; val sy = 690.0 / 590.0; val x0 = 0.0; val y0 = 183.0
        val l = lane({ y -> 800.0 + 1.5 * (590.0 - y) + 0.002 * (590.0 - y) * (590.0 - y) }, 50)
        val img = listOf(l.map { (x, y) -> (x * sx + x0).toFloat() to (y * sy + y0).toFloat() })
        val pts = LaneCleaner.cleanImage(img, sx, sy, x0, y0)
        val c = LaneCleaner.cleanImageCurves(img, sx, sy, x0, y0)
        assertEquals(1, c.size)
        assertEquals(1, pts.size)
        assertEquals(pts[0].maxOf { it.second }.toDouble(), c[0].yMax, 0.01)
        assertEquals(pts[0].minOf { it.second }.toDouble(), c[0].yMin, 0.01)
        for ((x, y) in pts[0]) assertEquals(x.toDouble(), c[0].x(y.toDouble()), 0.05)
    }
}
