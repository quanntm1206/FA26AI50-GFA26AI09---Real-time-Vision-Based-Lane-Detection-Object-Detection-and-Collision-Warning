package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/** app_fps_protocol_v1 amendment 5 (EV): warning / warning_end rows from the lead's warning level. */
class WarningEventsTest {
    private val ev = WarningEvents()

    private fun step(t: Long, level: Int, track: Int? = 7, ttc: Double? = null, range: Double? = null) =
        ev.update(t, level, track, ttc, range)

    @Test
    fun risingEdgeWritesAWarningRowAtTheFrameTime() {
        assertNull(step(1_000, 0))
        val row = step(2_000, 1, track = 7, ttc = 2.5, range = 18.0)
        assertNotNull(row)
        assertEquals(WarningRow(2_000, "warning", "level=1;track=7;ttc=2.500;range=18.00"), row)
    }

    @Test
    fun noDuplicateWhileHeld() {
        step(1, 0)
        assertNotNull(step(2, 2))
        for (t in 3L..20L) assertNull(step(t, 2))
    }

    @Test
    fun fallToZeroWritesAWarningEndRow() {
        step(1, 0)
        step(2, 1, track = 9, ttc = 2.0, range = 15.0)
        assertNull(step(3, 1, track = 9))
        val end = step(4, 0, track = 9, ttc = null, range = 16.5)
        assertEquals(WarningRow(4, "warning_end", "level=0;track=9;ttc=;range=16.50"), end)
        assertNull(step(5, 0))
    }

    @Test
    fun levelOneToTwoIsNotANewOnset() {
        step(1, 0)
        assertNotNull(step(2, 1))
        assertNull(step(3, 2))
        assertNull(step(4, 1))
        assertNull(step(5, 2))
        assertEquals("warning_end", step(6, 0)!!.kind)
    }

    @Test
    fun newOnsetAfterAnEndAndFallFromLevelTwoDirect() {
        step(1, 0)
        assertEquals("warning", step(2, 2)!!.kind)
        assertEquals("warning_end", step(3, 0)!!.kind)
        assertEquals("warning", step(4, 1)!!.kind)
    }

    @Test
    fun endRowKeepsTheTrackOfTheOnsetWhenTheLeadIsGone() {
        step(1, 1, track = 12, ttc = 2.0, range = 12.0)
        val end = step(2, 0, track = null)
        assertEquals("level=0;track=12;ttc=;range=", end!!.detail)
    }

    @Test
    fun leadSwitchWhileWarningHeldIsNoEdge() {
        step(1, 1, track = 3)
        assertNull(step(2, 1, track = 4))
        assertEquals("level=0;track=3;ttc=;range=", step(3, 0, track = 4)!!.detail)
    }

    @Test
    fun warningOnFirstFrameIsAnOnsetAndResetClearsTheState() {
        assertEquals("warning", step(1, 1)!!.kind)
        ev.reset()
        assertEquals("warning", step(2, 1)!!.kind)
        ev.reset()
        assertNull(step(3, 0))
    }

    @Test
    fun detailHasNoCommasAndEmptyFieldsForMissingValues() {
        assertEquals("level=1;track=;ttc=;range=", WarningEvents.detail(1, null, null, null))
        assertEquals("level=2;track=5;ttc=;range=", WarningEvents.detail(2, 5, Double.NaN, Double.POSITIVE_INFINITY))
        assertEquals(false, WarningEvents.detail(2, 5, 1.25, 10.126).contains(","))
        assertEquals("level=2;track=5;ttc=1.250;range=10.13", WarningEvents.detail(2, 5, 1.25, 10.126))
    }

    @Test
    fun leadLevelFollowsTheTracksCsvSource() {
        // app TTC: dtt levels, <= 1.5 s critical (2), <= 2.7 s warning (1)
        assertEquals(0, WarningEvents.leadLevel(true, false, null, null))
        assertEquals(0, WarningEvents.leadLevel(true, false, null, 2.71))
        assertEquals(1, WarningEvents.leadLevel(true, false, null, 2.7))
        assertEquals(1, WarningEvents.leadLevel(true, false, null, 1.51))
        assertEquals(2, WarningEvents.leadLevel(true, false, null, 1.5))
        assertEquals(0, WarningEvents.leadLevel(false, false, null, 0.5))
        // depth-stage TTC: the stage's level of the lead row, the app ttc is ignored
        assertEquals(2, WarningEvents.leadLevel(true, true, 2, 9.0))
        assertEquals(0, WarningEvents.leadLevel(true, true, null, 0.5))
        assertEquals(0, WarningEvents.leadLevel(false, true, 2, 0.5))
        // amendment_6d fix: stage TTC dropped by the on40 gate -> 0; kept -> the stage level; ungated unchanged
        assertEquals(0, WarningEvents.leadLevel(true, true, 2, null, stageGated = true))
        assertEquals(2, WarningEvents.leadLevel(true, true, 2, 1.2, stageGated = true))
        assertEquals(2, WarningEvents.leadLevel(true, true, 2, null))
    }
}
