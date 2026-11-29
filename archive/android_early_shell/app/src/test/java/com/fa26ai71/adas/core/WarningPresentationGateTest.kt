package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.LaneAlert
import com.fa26ai71.adas.runtime.RuntimeReadiness
import com.fa26ai71.adas.runtime.RuntimeUiState
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class WarningPresentationGateTest {
    private fun alert(severity: String = "intruding") = LaneAlert(
        side = "left",
        positionSeverity = severity,
        legalSeverity = "none",
        intrusionCm = 10.0,
        correctionDirection = "right",
        correctionCmRounded = 30,
        audioAllowed = true,
        hapticAllowed = true,
        reasonCodes = emptyList(),
    )

    private val ready = RuntimeReadiness(RuntimeUiState.READY, true, emptyList())

    @Test
    fun `numeric correction updates at no more than two hertz`() {
        val gate = WarningPresentationGate()

        assertTrue(gate.present(alert(), ready, 0L).showNumericCorrection)
        val rateLimited = gate.present(alert(), ready, 100_000_000L)
        assertFalse(rateLimited.showNumericCorrection)
        assertNull(rateLimited.correctionCmRounded)
        assertTrue("NUMERIC_RATE_LIMITED" in rateLimited.reasonCodes)
        assertTrue(gate.present(alert(), ready, 500_000_000L).showNumericCorrection)
    }

    @Test
    fun `cue cooldown suppresses repeats but permits severity escalation`() {
        val gate = WarningPresentationGate(cueCooldownNs = 2_000_000_000L)

        assertTrue(gate.present(alert("intruding"), ready, 0L).audioTriggered)
        assertFalse(gate.present(alert("intruding"), ready, 1_000_000_000L).audioTriggered)
        assertTrue(gate.present(alert("severe"), ready, 1_100_000_000L).audioTriggered)
    }

    @Test
    fun `invalid runtime readiness suppresses metric presentation`() {
        val blocked = RuntimeReadiness(
            RuntimeUiState.CALIBRATION_INVALID,
            false,
            listOf("CALIBRATION_INVALID"),
        )

        val presentation = WarningPresentationGate().present(alert(), blocked, 0L)

        assertFalse(presentation.visualAllowed)
        assertFalse(presentation.audioTriggered)
        assertFalse(presentation.hapticTriggered)
        assertFalse(presentation.showNumericCorrection)
        assertTrue("METRIC_WARNING_SUPPRESSED" in presentation.reasonCodes)
    }

    @Test
    fun `virtual thirty minute timeline remains bounded and rate limited`() {
        val gate = WarningPresentationGate()
        var numericUpdates = 0
        var audioCues = 0
        val framePeriodNs = 33_333_333L
        val frames = 30 * 60 * 30

        repeat(frames) { index ->
            val presentation = gate.present(alert(), ready, index * framePeriodNs)
            if (presentation.showNumericCorrection) numericUpdates += 1
            if (presentation.audioTriggered) audioCues += 1
        }

        assertTrue(numericUpdates <= 30 * 60 * 2 + 1)
        assertTrue(audioCues <= 30 * 60 / 2 + 1)
    }
}
