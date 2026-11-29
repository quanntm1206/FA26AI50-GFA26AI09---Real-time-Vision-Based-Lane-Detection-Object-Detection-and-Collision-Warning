package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.LanePositionEstimate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LaneWarningStateMachineTest {
    private fun estimate(
        timestampNs: Long,
        leftClearanceM: Double = 0.85,
        leftIntrusionM: Double = 0.0,
        centerOffsetM: Double = 0.0,
        lateralVelocityMps: Double = 0.0,
        uncertaintyM: Double = 0.04,
    ) = LanePositionEstimate(
        laneWidthM = 3.5,
        centerOffsetM = centerOffsetM,
        leftClearanceM = leftClearanceM,
        rightClearanceM = 0.85,
        leftIntrusionM = leftIntrusionM,
        rightIntrusionM = 0.0,
        correctionToCenterM = -centerOffsetM,
        headingErrorDeg = 0.0,
        lateralVelocityMps = lateralVelocityMps,
        uncertaintyM = uncertaintyM,
        state = "CENTERED",
        timestampNs = timestampNs,
    )

    @Test
    fun `approach and intrusion require persistence`() {
        val machine = LaneWarningStateMachine()
        assertEquals("CENTERED", machine.update(estimate(0L)).state)
        assertEquals("CENTERED", machine.update(estimate(100_000_000L, leftClearanceM = 0.1)).state)
        assertEquals(
            "APPROACHING_LEFT",
            machine.update(estimate(700_000_000L, leftClearanceM = 0.1)).state,
        )
        assertEquals(
            "APPROACHING_LEFT",
            machine.update(estimate(800_000_000L, leftClearanceM = -0.1, leftIntrusionM = 0.1)).state,
        )
        assertEquals(
            "INTRUDING_LEFT",
            machine.update(estimate(1_150_000_000L, leftClearanceM = -0.1, leftIntrusionM = 0.1)).state,
        )
    }

    @Test
    fun `numeric correction is hidden above uncertainty gate`() {
        val alert = LaneAlertBuilder.build(
            estimate(
                timestampNs = 0L,
                leftClearanceM = -0.1,
                leftIntrusionM = 0.1,
                centerOffsetM = 0.283,
                uncertaintyM = 0.11,
            ).copy(state = "INTRUDING_LEFT"),
        )

        assertNull(alert.correctionDirection)
        assertNull(alert.correctionCmRounded)
        assertTrue("NUMERIC_OUTPUT_SUPPRESSED" in alert.reasonCodes)
    }
}
