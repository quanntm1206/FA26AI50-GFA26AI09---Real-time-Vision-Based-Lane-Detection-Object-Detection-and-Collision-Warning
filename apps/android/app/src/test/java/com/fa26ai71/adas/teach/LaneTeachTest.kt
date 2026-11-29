package com.fa26ai71.adas.teach

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LaneTeachTest {
    private val rows = listOf(600.0, 620.0, 640.0, 660.0)

    /** Vertical-ish line through column [x] at all reference rows. */
    private fun line(x: Double) = listOf(Pt(x - 10, 560.0), Pt(x, 640.0), Pt(x + 10, 700.0))

    private fun profile() = TeachProfile(
        imageWidth = 1280, imageHeight = 720, cropTopFraction = 0.17, rows = rows,
        leftTouch = rows.map { 560.0 }, leftCenter = rows.map { 400.0 },
        rightCenter = rows.map { 880.0 }, rightTouch = rows.map { 720.0 },
        pitchDeg = 5.0, rollDeg = 0.0, createdUtc = "2026-10-03T00:00:00Z",
    )

    @Test fun xAtRowInterpolatesAndRefusesFarExtrapolation() {
        val l = listOf(Pt(100.0, 500.0), Pt(200.0, 700.0))
        assertEquals(150.0, LaneMath.xAtRow(l, 600.0)!!, 1e-9)
        assertNull(LaneMath.xAtRow(l, 300.0))
    }

    @Test fun egoSelectorPicksNearestLinesEachSide() {
        val ego = EgoSelector.select(listOf(line(100.0), line(400.0), line(880.0), line(1200.0)), listOf(640.0), 1280)
        assertEquals(400.0, ego.left[0]!!, 1e-9)
        assertEquals(880.0, ego.right[0]!!, 1e-9)
    }

    @Test fun teachAccumulatorAcceptsStableAndRejectsJitter() {
        val acc = TeachAccumulator(TeachPose.LEFT_TOUCH, rows)
        repeat(12) { acc.add(EgoSelector.select(listOf(line(560.0 + (it % 2)), line(900.0)), rows, 1280)) }
        val r = acc.finish()
        assertTrue(r.reason, r.ok)
        val bad = TeachAccumulator(TeachPose.LEFT_TOUCH, rows)
        repeat(12) { bad.add(EgoSelector.select(listOf(line(500.0 + 40.0 * (it % 3))), rows, 1280)) }
        assertFalse(bad.finish().ok)
    }

    @Test fun profileRoundTripsJsonAndOrdersRows() {
        val p = profile()
        val q = TeachProfile.fromJson(p.toJson())
        assertEquals(p, q)
        assertEquals(4, q.usableRows().size)
        assertTrue(q.complete())
    }

    @Test fun centredCarIsOkDriftingLeftApproachesThenCrosses() {
        val d = CrossingDetector(profile(), raiseFrames = 1, clearFrames = 1)
        assertEquals(LaneState.OK, d.update(listOf(line(400.0), line(880.0)), 5.0, 0.0).state)
        assertEquals(LaneState.APPROACH_LEFT, d.update(listOf(line(510.0), line(990.0)), 5.0, 0.0).state)  // progress 0.69
        assertEquals(LaneState.CROSS_LEFT, d.update(listOf(line(565.0), line(1045.0)), 5.0, 0.0).state)
    }

    @Test fun lineUnderTheCarKeepsTheSideItCameFrom() {
        val d = CrossingDetector(profile(), raiseFrames = 1, clearFrames = 1)
        d.update(listOf(line(565.0)), 5.0, 0.0)                         // crossing left
        // line has moved past the middle of the car (towards the right wheel) during a left lane change
        assertEquals(LaneState.CROSS_LEFT, d.update(listOf(line(700.0)), 5.0, 0.0).state)
    }

    @Test fun rightSideSymmetric() {
        val d = CrossingDetector(profile(), raiseFrames = 1, clearFrames = 1)
        assertEquals(LaneState.CROSS_RIGHT, d.update(listOf(line(240.0), line(715.0)), 5.0, 0.0).state)
    }

    @Test fun hysteresisNeedsConsecutiveFrames() {
        val d = CrossingDetector(profile(), raiseFrames = 2, clearFrames = 3)
        assertEquals(LaneState.OK, d.update(listOf(line(565.0)), 5.0, 0.0).state)        // first frame only
        assertEquals(LaneState.CROSS_LEFT, d.update(listOf(line(565.0)), 5.0, 0.0).state)
        assertEquals(LaneState.CROSS_LEFT, d.update(listOf(line(400.0), line(880.0)), 5.0, 0.0).state)
    }

    @Test fun tiltSuspendsWarnings() {
        val d = CrossingDetector(profile())
        val a = d.update(listOf(line(565.0)), 8.5, 0.0)
        assertEquals(LaneState.SUSPENDED_TILT, a.state)
        assertNotNull(a.reason)
    }

    @Test fun untaughtProfileIsReported() {
        val p = profile().copy(leftTouch = rows.map { null })
        assertEquals(LaneState.UNTAUGHT, CrossingDetector(p).update(listOf(line(400.0)), 5.0, 0.0).state)
    }

    @Test fun cropSpecKeepsCulaneAspectAndNearRows() {
        val c = CropSpec(1280, 720, 0.17)
        assertEquals(460, c.cropHeight)
        assertEquals(122, c.top)
        assertTrue(c.referenceRows().all { it > c.top + 0.79 * c.cropHeight && it < c.bottom })
    }
}
