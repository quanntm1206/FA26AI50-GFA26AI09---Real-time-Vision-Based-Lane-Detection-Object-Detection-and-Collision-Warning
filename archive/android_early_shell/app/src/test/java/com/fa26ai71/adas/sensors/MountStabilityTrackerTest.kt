package com.fa26ai71.adas.sensors

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MountStabilityTrackerTest {
    @Test
    fun `mount reference reports relative pitch and roll drift`() {
        val tracker = MountStabilityTracker()
        tracker.update(2.0, 0.5, 100L)
        assertTrue(tracker.captureReference())

        tracker.update(6.0, 1.0, 200L)
        val delta = tracker.delta() ?: error("expected mount delta")

        assertEquals(4.0, delta.pitchDeg, 0.0)
        assertEquals(0.5, delta.rollDeg, 0.0)
        assertFalse(delta.isStable(3.0))
    }
}
