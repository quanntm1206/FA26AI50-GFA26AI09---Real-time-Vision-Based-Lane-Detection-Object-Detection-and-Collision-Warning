package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RightPathWarningTest {
    // VP (500, 400) in a 1000 x 1000 frame, wheels at x 200 / 800 on the bottom row: at row 700 the edges are 350 / 650.
    private val cal = VirtualLaneCalibration.Result(500f, 400f, 200f, 800f, 1000, 1000)

    private fun track(
        x1: Float, x2: Float, y2: Float = 700f, cls: String = "motorcycle", range: Double? = 6.0, hits: Int = 3, decorative: Boolean = false,
    ) = Track(1, DetBox(x1, y2 - 150f, x2, y2, 0.9f, 0, cls), age = hits, hits = hits, rangeM = range, decorative = decorative)

    @Test
    fun edgeRunsFromWheelPointToVanishingPoint() {
        assertEquals(800f, RightPathGeom.edgeX(cal, cal.xRight, 1000f), 0.01f)
        assertEquals(650f, RightPathGeom.edgeX(cal, cal.xRight, 700f), 0.01f)
        assertEquals(500f, RightPathGeom.edgeX(cal, cal.xRight, 400f), 0.01f)
    }

    @Test
    fun objectOnTheRightEdgeOrJustOutsideIsOnPath() {
        assertTrue(RightPathGeom.onPath(cal, track(620f, 700f)))
        assertTrue("within the 0.3 m margin (50 px at this row)", RightPathGeom.onPath(cal, track(690f, 760f)))
    }

    @Test
    fun objectClearlyRightOrCentredOrLeftIsNot() {
        assertFalse("beyond the margin", RightPathGeom.onPath(cal, track(720f, 800f)))
        assertFalse("wide lead vehicle centred in the lane", RightPathGeom.onPath(cal, track(340f, 660f, cls = "car")))
        assertFalse("left side", RightPathGeom.onPath(cal, track(300f, 380f)))
        // addendum_80a: the device case, a vehicle ahead, offset right and wider than the path
        assertFalse("across the centre line", RightPathGeom.onPath(cal, track(440f, 760f, cls = "car")))
    }

    @Test
    fun farUnconfirmedDecorativeAndOtherClassesAreIgnored() {
        assertFalse(RightPathGeom.onPath(cal, track(620f, 700f, range = 15.0)))
        assertFalse("above the near rows", RightPathGeom.onPath(cal, track(505f, 540f, y2 = 440f)))
        assertFalse(RightPathGeom.onPath(cal, track(620f, 700f, hits = 1)))
        assertFalse(RightPathGeom.onPath(cal, track(620f, 700f, decorative = true)))
        assertFalse(RightPathGeom.onPath(cal, track(620f, 700f, cls = "traffic sign")))
    }

    @Test
    fun withoutRangeOnlyVeryNearObjectsCount() {
        assertFalse(RightPathGeom.onPath(cal, track(620f, 700f, y2 = 700f, range = null)))
        assertTrue(RightPathGeom.onPath(cal, track(700f, 790f, y2 = 900f, range = null)))
    }

    @Test
    fun turnsOnAfterHoldBeepsOnceAndTurnsOffAfterGap() {
        val w = RightPathWarning()
        val t = track(620f, 700f)
        val mps = 10.0 / 3.6
        assertFalse(w.update(0.0, t, mps, false).active)
        assertFalse(w.update(0.2, t, mps, false).active)
        val on = w.update(0.3, t, mps, false)
        assertTrue(on.active && on.started && on.sound)
        assertFalse(w.update(0.4, t, mps, false).sound)
        assertTrue("short gap keeps it", w.update(0.7, null, mps, false).active)
        val off = w.update(0.9, null, mps, false)
        assertTrue(off.ended && !off.active)
        // second episode inside the 3 s cooldown: shown, no beep until the cooldown passes
        w.update(1.0, t, mps, false)
        val again = w.update(1.3, t, mps, false)
        assertTrue(again.active && again.started)
        assertFalse(again.sound)
        assertTrue(w.update(3.31, t, mps, false).sound)
    }

    @Test
    fun noBeepWhenStoppedUnknownSpeedOrImminent() {
        for ((mps, imminent) in listOf(0.0 to false, null to false, 3.0 to true)) {
            val w = RightPathWarning()
            val t = track(620f, 700f)
            w.update(0.0, t, mps, imminent)
            val on = w.update(0.5, t, mps, imminent)
            assertTrue(on.active)
            assertFalse(on.sound)
        }
    }

    /** A straight lane boundary from [xBottom] at the bottom row towards ([vpX], 400). */
    private fun lane(xBottom: Float, vpX: Float) = (0..8).map { i ->
        val y = 600f + 40f * i
        (vpX + (xBottom - vpX) * (y - 400f) / 600f) to y
    }

    @Test
    fun pathFollowsTheLaneDirectionAndKeepsTheWheelPoints() {
        val h = PathHeading()
        // lane lines converging at x = 560: the camera is turned relative to the lane
        val out = h.update(0.0, cal, listOf(lane(50f, 560f), lane(950f, 560f)))
        assertTrue(h.followsLane)
        assertEquals(560f, out.vpX, 0.5f)
        assertEquals(cal.xLeft, out.xLeft, 0f)
        assertEquals(cal.xRight, out.xRight, 0f)
        assertEquals("one side is enough", 560f, PathHeading.laneVpX(cal, listOf(lane(950f, 560f)))!!, 0.5f)
    }

    @Test
    fun pathFallsBackToTheCalibrationWithoutAUsableLane() {
        val h = PathHeading()
        assertEquals(cal.vpX, h.update(0.0, cal, emptyList()).vpX, 0f)
        h.update(1.0, cal, listOf(lane(950f, 560f)))
        assertEquals("held for a short gap", 560f, h.update(1.5, cal, emptyList()).vpX, 0.5f)
        assertEquals(cal.vpX, h.update(2.1, cal, emptyList()).vpX, 0f)
        assertFalse(h.followsLane)
        assertNull("a line heading far away is not the lane", PathHeading.laneVpX(cal, listOf(lane(950f, 800f))))
    }

    @Test
    fun silentAboveFortyKmh() {
        val w = RightPathWarning()
        val t = track(620f, 700f)
        w.update(0.0, t, 20.0, false)
        val out = w.update(0.5, t, 20.0, false)
        assertFalse(out.active)
        assertNull(out.track)
    }
}
