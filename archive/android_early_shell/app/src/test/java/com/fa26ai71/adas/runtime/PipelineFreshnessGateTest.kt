package com.fa26ai71.adas.runtime

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PipelineFreshnessGateTest {
    @Test
    fun `only a recent valid output opens the pipeline gate`() {
        val gate = PipelineFreshnessGate(staleAfterNs = 300_000_000L)

        assertFalse(gate.isReady(1_000_000_000L))
        gate.record(1_000_000_000L, valid = true)
        assertTrue(gate.isReady(1_300_000_000L))
        assertFalse(gate.isReady(1_300_000_001L))
        gate.record(1_400_000_000L, valid = false)
        assertFalse(gate.isReady(1_400_000_000L))
        gate.record(1_350_000_000L, valid = true)
        assertFalse(gate.isReady(1_400_000_000L))
    }
}
