package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LeadSelectorTest {
    @Test
    fun selectsNearestInCorridor() {
        val tracks = listOf(
            Track(1, DetBox(100f, 400f, 200f, 500f, 0.9f, 2, "car"), 0, 1, 40.0, 2.0),
            Track(2, DetBox(560f, 400f, 700f, 520f, 0.9f, 2, "car"), 0, 1, 25.0, 2.0),
            Track(3, DetBox(900f, 400f, 1000f, 500f, 0.9f, 2, "car"), 0, 1, 15.0, 2.0),
        )
        val lead = LeadSelector.select(tracks, egoLane = null, frameW = 1280, frameH = 720)
        assertEquals(2, lead?.id)
    }

    @Test
    fun prefersEgoLanePolygon() {
        val left = listOf(500f to 720f, 520f to 400f)
        val right = listOf(780f to 720f, 760f to 400f)
        val tracks = listOf(
            Track(1, DetBox(600f, 450f, 700f, 550f, 0.9f, 2, "car"), 0, 1, 30.0, 1.0),
            Track(2, DetBox(100f, 450f, 180f, 550f, 0.9f, 2, "car"), 0, 1, 10.0, 1.0),
        )
        val lead = LeadSelector.select(tracks, LaneBoundary(left, right), 1280, 720)
        assertEquals(1, lead?.id)
    }

    @Test
    fun emptyWhenNoVehicles() {
        val tracks = listOf(
            Track(1, DetBox(10f, 10f, 20f, 20f, 0.9f, 8, "traffic light"), 0, 1, 5.0, 1.0),
        )
        assertNull(LeadSelector.select(tracks, null, 1280, 720))
    }
}
