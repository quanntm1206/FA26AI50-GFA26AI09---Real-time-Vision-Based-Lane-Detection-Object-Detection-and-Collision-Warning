package com.fa26ai71.adas.runtime

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LaneRuntimeTelemetryTest {
    @Test
    fun `telemetry reports percentile latency and output rate`() {
        val telemetry = LaneRuntimeTelemetry()
        telemetry.recordSuccess(0L, 1.0, 4.0, 1.0, 2)
        telemetry.recordSuccess(1_000_000_000L, 2.0, 8.0, 2.0, 3)
        telemetry.recordFailure(2_000_000_000L, "ORT_FAILURE")

        val summary = telemetry.summary(2_000_000_000L)

        assertEquals(2, summary.successCount)
        assertEquals(1, summary.failureCount)
        assertEquals(12.0, summary.p95TotalMs ?: error("missing p95"), 1e-9)
        assertEquals(1.0, summary.outputRateHz, 1e-9)
        assertTrue("ORT_FAILURE" in summary.failureReasons)
        assertTrue(summary.toJson().contains("\"p95_total_ms\":12.0"))
    }
}
