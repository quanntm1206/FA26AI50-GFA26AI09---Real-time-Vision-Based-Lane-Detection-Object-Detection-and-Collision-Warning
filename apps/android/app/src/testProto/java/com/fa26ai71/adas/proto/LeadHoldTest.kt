package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LeadHoldTest {
    private fun rec(
        trackId: Int,
        rng: Double,
        lat: Double? = 0.0,
        x: Float = 640f,
        y2: Float = 500f,
    ): Track {
        val box = DetBox(x - 40f, y2 - 80f, x + 40f, y2, 0.9f, 2, "car")
        return Track(trackId, box, age = 0, hits = 1, rangeM = rng, rangeSigmaM = 0.3)
    }

    private fun egoLane(): LaneBoundary {
        val left = listOf(500f to 720f, 520f to 400f)
        val right = listOf(780f to 720f, 760f to 400f)
        return LaneBoundary(left, right)
    }

    @Test
    fun holdWithinWindow() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0, lat = 0.1)
        val r0 = h.update(
            selected, listOf(selected), t0,
            lateralMOf = { 0.1 },
            relationOf = { "SAME_LANE" },
        )
        assertTrue(r0.lead === selected)
        assertTrue("LEAD_SELECTED" in r0.reasons)

        val t1 = t0 + 1_000_000_000L
        val heldRec = rec(1, rng = 49.0, lat = 0.2)
        val r1 = h.update(
            null, listOf(heldRec), t1,
            lateralMOf = { 0.2 },
            relationOf = { "UNKNOWN" },
        )
        assertNotNull(r1.lead)
        assertEquals(1, r1.lead!!.id)
        assertEquals(listOf("LEAD_HELD"), r1.reasons)
    }

    @Test
    fun releaseAfterHoldS() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, relationOf = { "SAME_LANE" })
        val tLate = t0 + 2_000_000_001L
        val heldRec = rec(1, rng = 50.0)
        val r = h.update(
            null, listOf(heldRec), tLate,
            lateralMOf = { 0.0 },
            relationOf = { "UNKNOWN" },
        )
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_HOLD_EXPIRED"), r.reasons)
    }

    @Test
    fun releaseOnAdjacent() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, relationOf = { "SAME_LANE" })
        val t1 = t0 + 500_000_000L
        val adj = rec(1, rng = 50.0)
        val r = h.update(
            null, listOf(adj), t1,
            lateralMOf = { 0.0 },
            relationOf = { "ADJACENT" },
        )
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_ADJACENT"), r.reasons)
    }

    @Test
    fun releaseOnLateralJumpMetres() {
        val h = LeadHold(holdS = 2.0, maxLateralJumpM = 1.5)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, relationOf = { "SAME_LANE" })
        val t1 = t0 + 500_000_000L
        val jumped = rec(1, rng = 50.0)
        val r = h.update(
            null, listOf(jumped), t1,
            lateralMOf = { 2.0 },
            relationOf = { "UNKNOWN" },
        )
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_LATERAL_JUMP"), r.reasons)
    }

    @Test
    fun releaseOnRangeJump() {
        val h = LeadHold(holdS = 2.0, maxRangeJumpFrac = 0.3)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, relationOf = { "SAME_LANE" })
        val t1 = t0 + 500_000_000L
        val jumped = rec(1, rng = 70.0) // 40% jump
        val r = h.update(
            null, listOf(jumped), t1,
            lateralMOf = { 0.0 },
            relationOf = { "UNKNOWN" },
        )
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_RANGE_JUMP"), r.reasons)
    }

    @Test
    fun resetClearsHold() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, relationOf = { "SAME_LANE" })
        h.reset()
        val t1 = t0 + 500_000_000L
        val heldRec = rec(1, rng = 50.0)
        val r = h.update(
            null, listOf(heldRec), t1,
            lateralMOf = { 0.0 },
            relationOf = { "UNKNOWN" },
        )
        assertNull(r.lead)
        assertEquals(emptyList<String>(), r.reasons)
    }

    @Test
    fun imageSpaceHoldInsideWidenedLane() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0, x = 640f)
        val ego = egoLane()
        val r0 = h.update(selected, listOf(selected), t0, egoLane = ego)
        assertEquals(listOf("LEAD_SELECTED"), r0.reasons)

        val t1 = t0 + 500_000_000L
        val heldRec = rec(1, rng = 49.0, x = 640f)
        val r1 = h.update(null, listOf(heldRec), t1, egoLane = ego)
        assertEquals(listOf("LEAD_HELD"), r1.reasons)
        assertEquals(1, r1.lead!!.id)
    }

    @Test
    fun imageSpaceReleaseOutsideWidenedLane() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0, x = 640f)
        val ego = egoLane()
        h.update(selected, listOf(selected), t0, egoLane = ego)

        val t1 = t0 + 500_000_000L
        // Far left of ego lane (and outside 0.5-width pad).
        val outside = rec(1, rng = 50.0, x = 100f)
        val r = h.update(null, listOf(outside), t1, egoLane = ego)
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_LATERAL_JUMP"), r.reasons)
    }

    @Test
    fun releaseOnMissingTrack() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 })
        val t1 = t0 + 500_000_000L
        val other = rec(2, rng = 40.0)
        val r = h.update(null, listOf(other), t1, lateralMOf = { 0.0 })
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_MISSING"), r.reasons)
    }

    @Test
    fun releaseOnStale() {
        val h = LeadHold(holdS = 2.0)
        val t0 = 1_000_000_000L
        val selected = rec(1, rng = 50.0)
        h.update(selected, listOf(selected), t0, lateralMOf = { 0.0 }, staleOf = { false })
        val t1 = t0 + 500_000_000L
        val heldRec = rec(1, rng = 50.0)
        val r = h.update(null, listOf(heldRec), t1, lateralMOf = { 0.0 }, staleOf = { true })
        assertNull(r.lead)
        assertEquals(listOf("LEAD_RELEASED_STALE"), r.reasons)
    }
}
