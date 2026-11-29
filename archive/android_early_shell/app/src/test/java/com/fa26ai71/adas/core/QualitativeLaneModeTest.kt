package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.FrameRecordV2
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class QualitativeLaneModeTest {
    private val json = Json { explicitNulls = true }

    @Test
    fun `lookahead observation never becomes current footprint measurement or warning`() {
        val output = QualitativeLaneMode.fromObservation(2, calibrationValid = true, fresh = true, timestampNs = 1L)
        assertEquals("LOOKAHEAD_OBSERVED_UNVERIFIED", output.observationCode)
        assertNull(output.position.leftIntrusionM)
        assertNull(output.position.centerOffsetM)
        assertNull(output.position.correctionToCenterM)
        assertNull(output.alert.intrusionCm)
        assertFalse(output.alert.audioAllowed)
        assertFalse(output.alert.hapticAllowed)
        assertTrue("NEAR_FIELD_COVERAGE_UNVERIFIED" in output.position.reasonCodes)
    }

    @Test
    fun `invalid calibration stale and no lane fail closed`() {
        val invalid = QualitativeLaneMode.fromObservation(2, calibrationValid = false, fresh = true, timestampNs = 1L)
        val stale = QualitativeLaneMode.fromObservation(2, calibrationValid = true, fresh = false, timestampNs = 2L)
        val missing = QualitativeLaneMode.fromObservation(0, calibrationValid = true, fresh = true, timestampNs = 3L)
        assertEquals("UNKNOWN", invalid.position.state)
        assertEquals("UNKNOWN", stale.position.state)
        assertEquals("UNKNOWN", missing.position.state)
        assertTrue("CALIBRATION_INVALID" in invalid.position.reasonCodes)
        assertTrue("LANE_STALE" in stale.position.reasonCodes)
        assertTrue("NO_LANE_OBSERVED" in missing.position.reasonCodes)
        assertFalse(stale.alert.audioAllowed)
    }

    @Test
    fun `one boundary and high uncertainty cannot restore numeric correction`() {
        val one = QualitativeLaneMode.fromObservation(1, calibrationValid = true, fresh = true, timestampNs = 1L)
        val high = QualitativeLaneMode.fromObservation(2, calibrationValid = true, fresh = true, timestampNs = 2L, uncertaintyM = 0.11)
        assertNull(one.position.correctionToCenterM)
        assertNull(high.position.correctionToCenterM)
        assertTrue("ONE_BOUNDARY_NO_CENTER" in one.position.reasonCodes)
        assertTrue("UNCERTAINTY_ABOVE_10CM" in high.position.reasonCodes)
    }

    @Test
    fun `contract v2 serializes explicit null and reasons`() {
        val output = QualitativeLaneMode.fromObservation(2, calibrationValid = true, fresh = true, timestampNs = 1L)
        val frame = FrameRecordV2(frameId = "f1", timestampNs = 1L, lanePosition = output.position, laneAlert = output.alert)
        val encoded = QualitativeLaneMode.encodeFrame(frame)
        assertTrue(encoded.contains("\"correction_to_center_m\":null"))
        assertTrue(encoded.contains("\"left_intrusion_m\":null"))
        assertTrue(encoded.contains("NEAR_FIELD_COVERAGE_UNVERIFIED"))
        assertEquals(frame, FrameRecordV2.decodeStrict(encoded, json))
    }
}
