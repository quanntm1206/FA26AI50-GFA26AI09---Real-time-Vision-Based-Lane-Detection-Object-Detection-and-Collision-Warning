package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** VirtualLane (amendment 6, VL): hand-derived numbers and the sign convention of the corridor; shared fixtures are in LaneMirrorFixtureTest. */
class VirtualLaneTest {
    private val delta = 1e-3f

    /** 1000 x 600, vanishing point (500, 300), boundaries 100 / 900 at the bottom row */
    private fun calibrated() = VirtualLane.fromCalibration(VpPoint(500f, 300f), 100f, 900f, 1000, 600)

    private fun geometry(vp: VpPoint, carWidthM: Float = 1.8f, camH: Float = 1.5f, fy: Float = 800f, fx: Float = fy) =
        VirtualLane.fromGeometry(vp, 1000, 600, carWidthM, camH, fy, fx)

    @Test
    fun calibratedLinesGoFromTheBottomRowToTheVanishingPoint() {
        // end row = 300 + 0.08 * 600 = 348; step 100 -> 600, 500, 400, then 348
        val (l, r) = calibrated().lines(100f)
        val ys = listOf(600f, 500f, 400f, 348f)
        assertEquals(ys, l.map { it.second })
        assertEquals(ys, r.map { it.second })
        val xl = listOf(100f, 233.3333f, 366.6667f, 436f)
        val xr = listOf(900f, 766.6667f, 633.3333f, 564f)
        for (i in ys.indices) {
            assertEquals(xl[i], l[i].first, delta)
            assertEquals(xr[i], r[i].first, delta)
        }
    }

    @Test
    fun theLastRowIsNotDuplicatedWhenItIsOnTheGrid() {
        // 252 = 2 * 126: rows 600, 474, 348
        val (l, r) = calibrated().lines(126f)
        assertEquals(listOf(600f, 474f, 348f), l.map { it.second })
        val xl = listOf(100f, 268f, 436f)
        val xr = listOf(900f, 732f, 564f)
        for (i in xl.indices) {
            assertEquals(xl[i], l[i].first, delta)
            assertEquals(xr[i], r[i].first, delta)
        }
    }

    @Test
    fun aStepLargerThanTheSpanGivesTheBottomAndTheEndRow() {
        val (l, _) = calibrated().lines(1000f)
        assertEquals(listOf(600f, 348f), l.map { it.second })
    }

    @Test
    fun widthGrowsLinearlyFromZeroAtTheHorizon() {
        val v = calibrated()
        assertEquals(800f, v.widthAt(600f), delta)
        assertEquals(400f, v.widthAt(450f), delta)
        assertEquals(128f, v.widthAt(348f), delta)
        assertEquals(0f, v.widthAt(300f), 0f)
        assertEquals(0f, v.widthAt(100f), 0f)      // above the horizon: no negative width
    }

    @Test
    fun linesWidthEqualsWidthAt() {
        val v = calibrated()
        val (l, r) = v.lines(37f)
        assertEquals(l.size, r.size)
        for (i in l.indices) assertEquals(v.widthAt(l[i].second), r[i].first - l[i].first, 1e-2f)
    }

    @Test
    fun geometryCorridorIsWiderAtTheBottomThanNearTheHorizonAndCentredNearCx() {
        // sign convention: the horizon row (300) is above the bottom row (600)
        val v = geometry(VpPoint(500f, 300f))
        val (l, r) = v.lines(50f)
        assertTrue(v.widthAt(600f) > v.widthAt(450f))
        assertTrue(v.widthAt(450f) > v.widthAt(348f))
        assertTrue(v.widthAt(348f) > 0f)
        for (i in l.indices) {
            assertTrue("left of right at row ${l[i].second}", l[i].first < r[i].first)
            assertEquals("centred near cx at row ${l[i].second}", 500f, (l[i].first + r[i].first) / 2f, 1f)
        }
        // wider towards the bottom, line by line
        for (i in 1 until l.size) assertTrue(r[i - 1].first - l[i - 1].first > r[i].first - l[i].first)
        assertEquals(320f, v.xL, delta)
        assertEquals(680f, v.xR, delta)
    }

    @Test
    fun geometryBoundaryIsTheInverseOfTheGeoCorridorFormula() {
        // GeoCorridor: X = (u - cx) * camH / (y - horizonY); the boundary of a car-width corridor must give X = +-0.9 m at every row
        val v = geometry(VpPoint(500f, 300f), carWidthM = 1.8f, camH = 1.5f)
        val (l, r) = v.lines(25f)
        for (i in l.indices) {
            val dy = l[i].second - 300f
            assertEquals(-0.9f, (l[i].first - 500f) * 1.5f / dy, 1e-3f)
            assertEquals(0.9f, (r[i].first - 500f) * 1.5f / dy, 1e-3f)
        }
        assertEquals(360f, v.widthAt(600f), delta)
        assertEquals(252f, v.widthAt(510f), delta)
        assertEquals(57.6f, v.widthAt(348f), delta)
    }

    @Test
    fun geometryLinesKnownValues() {
        val (l, r) = geometry(VpPoint(500f, 300f)).lines(150f)
        assertEquals(listOf(600f, 450f, 348f), l.map { it.second })
        val xl = listOf(320f, 410f, 471.2f)
        val xr = listOf(680f, 590f, 528.8f)
        for (i in xl.indices) {
            assertEquals(xl[i], l[i].first, delta)
            assertEquals(xr[i], r[i].first, delta)
        }
    }

    @Test
    fun geometryWithAVanishingPointOffTheCentreStaysCentredAtTheBottomAndConvergesToTheVp() {
        val v = geometry(VpPoint(540f, 300f))
        assertEquals(320f, v.xL, delta)
        assertEquals(680f, v.xR, delta)
        val (l, r) = v.lines(300f)
        assertEquals(listOf(600f, 348f), l.map { it.second })
        assertEquals(504.8f, l[1].first, delta)
        assertEquals(562.4f, r[1].first, delta)
        assertEquals(57.6f, v.widthAt(348f), delta)
    }

    @Test
    fun aHigherHorizonOrAWiderCarWidensTheBottomAndALargerCameraHeightNarrowsIt() {
        val base = geometry(VpPoint(500f, 300f)).widthAt(600f)
        assertTrue(geometry(VpPoint(500f, 250f)).widthAt(600f) > base)         // horizon up (pitch down in the image): wider
        assertTrue(geometry(VpPoint(500f, 350f)).widthAt(600f) < base)
        assertTrue(geometry(VpPoint(500f, 300f), carWidthM = 2.0f).widthAt(600f) > base)
        assertTrue(geometry(VpPoint(500f, 300f), camH = 1.8f).widthAt(600f) < base)
        assertEquals(360f, base, delta)
    }

    @Test
    fun fyOnlyEntersAsTheRatioFxOverFy() {
        val base = geometry(VpPoint(500f, 300f), fy = 800f)
        assertEquals(base.xL, geometry(VpPoint(500f, 300f), fy = 2663f).xL, delta)
        assertEquals(base.xR, geometry(VpPoint(500f, 300f), fy = 1.5f).xR, delta)
        val wide = geometry(VpPoint(500f, 300f), fy = 800f, fx = 880f)         // fx / fy = 1.1
        assertEquals(base.widthAt(600f) * 1.1f, wide.widthAt(600f), 1e-2f)
    }

    @Test
    fun aVanishingPointOnOrBelowTheBottomRowIsRejected() {
        var failed = 0
        for (vp in listOf(VpPoint(500f, 600f), VpPoint(500f, 700f))) {
            try { geometry(vp) } catch (e: IllegalArgumentException) { failed++ }
            try { VirtualLane.fromCalibration(vp, 100f, 900f, 1000, 600) } catch (e: IllegalArgumentException) { failed++ }
        }
        assertEquals(4, failed)
    }

    @Test(expected = IllegalArgumentException::class)
    fun calibrationNeedsLeftBeforeRight() { VirtualLane.fromCalibration(VpPoint(500f, 300f), 900f, 100f, 1000, 600) }

    @Test(expected = IllegalArgumentException::class)
    fun stepMustBePositive() { calibrated().lines(0f) }

    @Test(expected = IllegalArgumentException::class)
    fun geometryRejectsAZeroFocalLength() { geometry(VpPoint(500f, 300f), fy = 0f) }

    @Test
    fun noRowsWhenTheEndRowIsBelowTheBottomRow() {
        // y0 = 570: end row 570 + 48 = 618 > 600
        val (l, r) = VirtualLane.fromCalibration(VpPoint(500f, 570f), 100f, 900f, 1000, 600).lines(10f)
        assertTrue(l.isEmpty() && r.isEmpty())
    }
}
