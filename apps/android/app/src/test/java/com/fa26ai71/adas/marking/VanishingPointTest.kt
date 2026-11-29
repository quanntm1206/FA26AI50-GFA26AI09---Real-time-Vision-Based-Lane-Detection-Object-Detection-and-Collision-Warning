package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** VanishingPoint (amendment 6, VP): hand-made converging lines; the shared fixtures are in LaneMirrorFixtureTest. */
class VanishingPointTest {
    private val ys = listOf(600, 560, 520, 480, 440, 400, 360, 320)

    /** x = vx + s * (y - vy) at every y of [rows], as (x, y). */
    private fun lane(vx: Float, vy: Float, s: Float, rows: List<Int> = ys): List<Pair<Float, Float>> =
        rows.map { (vx + s * (it - vy)) to it.toFloat() }

    private fun left(vx: Float, vy: Float) = lane(vx, vy, -1f)
    private fun right(vx: Float, vy: Float) = lane(vx, vy, 0.75f)

    /** 1000 x 600 image */
    private fun est(window: Int = 60) = VanishingPoint(1000, 600, window = window)

    private fun feed(e: VanishingPoint, vx: Float, vy: Float, n: Int = 1) {
        repeat(n) { assertTrue(e.update(left(vx, vy), right(vx, vy))) }
    }

    @Test
    fun constantsAreTheRegisteredOnes() {
        assertEquals(5, VanishingPoint.MIN_ACCEPTED)
        assertEquals(60, VanishingPoint.DEFAULT_WINDOW)
        assertEquals(0.45f, VanishingPoint.DEFAULT_FALLBACK_HORIZON_FRAC, 0f)
        assertEquals(0.4, VanishingPoint.LOWER_SHARE, 0.0)
        assertEquals(3, VanishingPoint.MIN_POINTS)
        assertEquals(0.30, VanishingPoint.Y_MIN_FRAC, 0.0)
        assertEquals(0.60, VanishingPoint.Y_MAX_FRAC, 0.0)
    }

    @Test
    fun fallbackUntilFiveResultsAreAccepted() {
        val e = est()
        assertEquals(VpPoint(500f, 270f), e.vp())
        assertFalse(e.isEstablished())
        assertNull(e.mad())
        feed(e, 520f, 240f, 4)
        assertEquals(4, e.count())
        assertEquals(VpPoint(500f, 270f), e.vp())
        assertNull(e.mad())
        feed(e, 520f, 240f)
        assertEquals(5, e.count())
        assertTrue(e.isEstablished())
        assertEquals(520f, e.vp().x, 1e-3f)
        assertEquals(240f, e.vp().y, 1e-3f)
    }

    @Test
    fun fallbackHorizonFractionIsAParameter() {
        assertEquals(VpPoint(500f, 240f), VanishingPoint(1000, 600, fallbackHorizonFrac = 0.4f).vp())
    }

    @Test
    fun threeLowerPointsRecoverTheIntersectionExactly() {
        val e = est()
        feed(e, 520f, 240f, 5)
        assertEquals(520f, e.vp().x, 1e-3f)
        assertEquals(240f, e.vp().y, 1e-3f)
        val mad = e.mad()
        assertNotNull(mad)
        assertEquals(0f, mad!!.x, 1e-3f)
        assertEquals(0f, mad.y, 1e-3f)
    }

    @Test
    fun noisySyntheticLinesRecoverTheVpWithinTwoPixels() {
        // 1920 x 1080, VP (1000, 540); rows 880..660 every 10 px, so the lower 40 % are the 9 rows 880..800 (odd count, alternating noise:
        // the slope error cancels, the line shifts by amplitude / 9)
        val e = VanishingPoint(1920, 1080)
        val rows = (880 downTo 660 step 10).toList()
        for (k in 0 until 12) {
            val amp = 1.5f + 0.1f * (k % 3)
            fun noisy(s: Float) = rows.mapIndexed { i, y -> (1000f + s * (y - 540f) + (if (i % 2 == 0) amp else -amp)) to y.toFloat() }
            assertTrue(e.update(noisy(-1.2f), noisy(0.9f)))
        }
        assertEquals(1000f, e.vp().x, 2f)
        assertEquals(540f, e.vp().y, 2f)
        assertTrue(e.mad()!!.x < 2f)
    }

    @Test
    fun medianRejectsOutliersAndBreaksOnlyWhenHalfOfTheWindowIsWrong() {
        val e = est()
        feed(e, 520f, 240f, 5)
        feed(e, 700f, 300f, 4)   // 9 results, 4 of them wrong
        assertEquals(520f, e.vp().x, 1e-3f)
        assertEquals(240f, e.vp().y, 1e-3f)
        assertEquals(0f, e.mad()!!.x, 1e-3f)
        feed(e, 700f, 300f)      // 5 : 5 -> the mean of the two middle values
        assertEquals(610f, e.vp().x, 1e-3f)
        assertEquals(270f, e.vp().y, 1e-3f)
        assertEquals(90f, e.mad()!!.x, 1e-3f)
        assertEquals(30f, e.mad()!!.y, 1e-3f)
    }

    @Test
    fun windowKeepsTheLastAcceptedResultsOnly() {
        val e = est(window = 5)
        feed(e, 520f, 240f, 5)
        feed(e, 600f, 300f)
        assertEquals(5, e.count())
        assertEquals(520f, e.vp().x, 1e-3f)
        feed(e, 600f, 300f, 2)   // A A B B B in the window
        assertEquals(600f, e.vp().x, 1e-3f)
        assertEquals(300f, e.vp().y, 1e-3f)
        feed(e, 600f, 300f, 2)
        assertEquals(600f, e.vp().x, 1e-3f)
        assertEquals(0f, e.mad()!!.x, 1e-3f)
        assertEquals(5, e.count())
    }

    @Test
    fun intersectionsOutsideTheHorizonBandOrTheImageAreRejected() {
        val e = est()
        feed(e, 520f, 240f, 5)
        val before = e.vp()
        // VP row 100 (< 0.30 H = 180) and row 400 (> 0.60 H = 360)
        assertFalse(e.update(lane(500f, 100f, -0.5f), lane(500f, 100f, 0.5f)))
        assertFalse(e.update(lane(500f, 400f, -0.5f), lane(500f, 400f, 0.5f)))
        // VP column 1100 (> W)
        assertFalse(e.update(lane(1100f, 300f, -1f), lane(1100f, 300f, 0.75f)))
        // VP column -50 (< 0)
        assertFalse(e.update(lane(-50f, 300f, -1f), lane(-50f, 300f, 0.75f)))
        assertEquals(5, e.count())
        assertEquals(before, e.vp())
    }

    @Test
    fun theBandEdgesAreAccepted() {
        val a = est()
        assertTrue(a.update(lane(500f, 180f, -0.5f), lane(500f, 180f, 0.5f)))   // 0.30 H
        val b = est()
        assertTrue(b.update(lane(500f, 360f, -0.5f), lane(500f, 360f, 0.5f)))   // 0.60 H
        assertTrue(b.update(lane(0f, 300f, -1f), lane(0f, 300f, 0.75f)))        // x = 0
    }

    @Test
    fun parallelShortAndMissingLanesAreRejected() {
        val e = est()
        feed(e, 520f, 240f, 5)
        val par = { dx: Float -> ys.map { (300f + dx + 0.5f * (600 - it)) to it.toFloat() } }
        assertFalse(e.update(par(0f), par(400f)))
        assertFalse(e.update(listOf(160f to 600f, 200f to 560f), right(520f, 240f)))     // one point in the lower 40 %
        assertFalse(e.update(null, right(520f, 240f)))
        assertFalse(e.update(left(520f, 240f), null))
        assertFalse(e.update(left(520f, 240f), emptyList()))
        assertFalse(e.update(listOf(100f to 500f, 120f to 500f, 140f to 500f), right(520f, 240f)))   // all on one row
        assertEquals(5, e.count())
    }

    @Test
    fun onlyTheLowerFortyPercentOfALaneIsFitted() {
        // lower three rows on the true line, the far five rows bent far away (a bar onto a neighbouring marking)
        val bent = { l: List<Pair<Float, Float>> -> l.mapIndexed { i, p -> if (i >= 3) (p.first + 300f) to p.second else p } }
        val e = est()
        repeat(5) { assertTrue(e.update(bent(left(520f, 240f)), right(520f, 240f))) }
        assertEquals(520f, e.vp().x, 1e-3f)
        assertEquals(240f, e.vp().y, 1e-3f)
    }

    @Test
    fun lowerLineIsTheLeastSquaresLineOfTheLowerPart() {
        val l = VanishingPoint.lowerLine(left(520f, 240f))!!
        assertEquals(-1.0, l.b, 1e-9)
        assertEquals(520.0 + 240.0, l.a, 1e-6)
        assertEquals(400.0, l.xAt(360.0), 1e-6)
        assertNull(VanishingPoint.lowerLine(listOf(1f to 1f, 2f to 2f)))
        // order of the points does not matter
        val shuffled = left(520f, 240f).reversed()
        assertEquals(l.b, VanishingPoint.lowerLine(shuffled)!!.b, 1e-9)
    }

    @Test
    fun medianOfEvenAndOddCounts() {
        assertEquals(3.0, VanishingPoint.median(listOf(5.0, 1.0, 3.0)), 0.0)
        assertEquals(2.5, VanishingPoint.median(listOf(4.0, 1.0, 3.0, 2.0)), 0.0)
    }

    @Test
    fun fixedOverrideWinsAndKeepsTheEstimateRunning() {
        val e = est()
        e.setFixed(510f, 250f)
        assertEquals(VpPoint(510f, 250f), e.vp())
        assertTrue(e.isEstablished())
        assertEquals(0, e.count())
        feed(e, 520f, 240f, 5)
        assertEquals(VpPoint(510f, 250f), e.vp())
        e.clearFixed()
        assertEquals(520f, e.vp().x, 1e-3f)
        e.reset()
        assertEquals(0, e.count())
        assertEquals(VpPoint(500f, 270f), e.vp())
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsAZeroWindow() { VanishingPoint(1000, 600, window = 0) }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsAnEmptyImage() { VanishingPoint(0, 600) }
}
