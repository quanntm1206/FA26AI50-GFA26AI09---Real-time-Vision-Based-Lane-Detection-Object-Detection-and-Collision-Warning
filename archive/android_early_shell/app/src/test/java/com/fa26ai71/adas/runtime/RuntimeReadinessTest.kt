package com.fa26ai71.adas.runtime

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RuntimeReadinessTest {
    @Test
    fun `metric warnings fail closed until camera calibration and models are ready`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.INVALID,
            detectorReady = false,
            laneReady = true,
            pipelineReady = false,
        )

        assertEquals(RuntimeUiState.CALIBRATION_INVALID, readiness.uiState)
        assertFalse(readiness.metricWarningsAllowed)
        assertTrue("CALIBRATION_INVALID" in readiness.reasonCodes)
        assertTrue("DETECTOR_MODEL_UNAVAILABLE" in readiness.reasonCodes)
    }

    @Test
    fun `all mandatory inputs enable metric warnings`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.VALID,
            detectorReady = true,
            laneReady = true,
            pipelineReady = true,
        )

        assertEquals(RuntimeUiState.READY, readiness.uiState)
        assertTrue(readiness.metricWarningsAllowed)
        assertTrue(readiness.reasonCodes.isEmpty())
    }

    @Test
    fun `missing model is degraded and keeps detailed reason codes`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.VALID,
            detectorReady = false,
            laneReady = true,
            pipelineReady = true,
            additionalReasonCodes = listOf("MODEL_SESSION_CREATE_FAILED"),
        )

        assertEquals(RuntimeUiState.DEGRADED, readiness.uiState)
        assertFalse(readiness.metricWarningsAllowed)
        assertTrue("MODEL_SESSION_CREATE_FAILED" in readiness.reasonCodes)
    }

    @Test
    fun `moderate thermal state limits runtime without disabling fresh metrics`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.VALID,
            detectorReady = true,
            laneReady = true,
            pipelineReady = true,
            thermalState = RuntimeThermalState.LIMITED,
        )

        assertEquals(RuntimeUiState.THERMAL_LIMITED, readiness.uiState)
        assertTrue(readiness.metricWarningsAllowed)
        assertTrue("THERMAL_THROTTLING" in readiness.reasonCodes)
    }

    @Test
    fun `critical thermal state disables metric warnings`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.VALID,
            detectorReady = true,
            laneReady = true,
            pipelineReady = true,
            thermalState = RuntimeThermalState.CRITICAL,
        )

        assertEquals(RuntimeUiState.THERMAL_LIMITED, readiness.uiState)
        assertFalse(readiness.metricWarningsAllowed)
        assertTrue("THERMAL_CRITICAL" in readiness.reasonCodes)
    }

    @Test
    fun `camera startup is degraded rather than calibration invalid`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = false,
            calibrationState = CalibrationRuntimeState.UNKNOWN,
            detectorReady = false,
            laneReady = false,
            pipelineReady = false,
        )

        assertEquals(RuntimeUiState.DEGRADED, readiness.uiState)
        assertFalse(readiness.metricWarningsAllowed)
        assertTrue("CALIBRATION_PENDING" in readiness.reasonCodes)
    }

    @Test
    fun `sessions alone cannot arm metrics before successful pipeline output`() {
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = true,
            calibrationState = CalibrationRuntimeState.VALID,
            detectorReady = true,
            laneReady = true,
            pipelineReady = false,
        )

        assertEquals(RuntimeUiState.DEGRADED, readiness.uiState)
        assertFalse(readiness.metricWarningsAllowed)
        assertTrue("PIPELINE_NOT_READY" in readiness.reasonCodes)
    }
}
