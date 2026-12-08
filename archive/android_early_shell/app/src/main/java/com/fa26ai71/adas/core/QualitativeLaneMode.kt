package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.LaneAlert
import com.fa26ai71.adas.contracts.LanePositionEstimate
import com.fa26ai71.adas.contracts.FrameRecordV2
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/** Pixel-lane observation only. Never converts lookahead geometry into ego-footprint metres. */
data class QualitativeLaneOutput(
    val observationCode: String,
    val position: LanePositionEstimate,
    val alert: LaneAlert,
)

object QualitativeLaneMode {
    private val explicitJson = Json { explicitNulls = true; encodeDefaults = true }

    fun encodeFrame(frame: FrameRecordV2): String = explicitJson.encodeToString(frame)

    fun fromObservation(
        laneCount: Int,
        calibrationValid: Boolean,
        fresh: Boolean,
        timestampNs: Long,
        uncertaintyM: Double? = null,
    ): QualitativeLaneOutput {
        require(laneCount >= 0)
        require(timestampNs >= 0L)
        require(uncertaintyM == null || uncertaintyM.isFinite() && uncertaintyM >= 0.0)
        val reasons = mutableListOf("NUMERIC_LANE_MODE_DISABLED", "NEAR_FIELD_COVERAGE_UNVERIFIED")
        if (!calibrationValid) reasons += "CALIBRATION_INVALID"
        if (!fresh) reasons += "LANE_STALE"
        if (laneCount == 0) reasons += "NO_LANE_OBSERVED"
        if (laneCount == 1) reasons += "ONE_BOUNDARY_NO_CENTER"
        if (uncertaintyM != null && uncertaintyM > 0.10) reasons += "UNCERTAINTY_ABOVE_10CM"
        val observed = calibrationValid && fresh && laneCount > 0
        val position = LanePositionEstimate(
            state = "UNKNOWN",
            uncertaintyM = uncertaintyM,
            reasonCodes = reasons,
            timestampNs = timestampNs,
        )
        val alert = LaneAlert(
            positionSeverity = "unknown",
            legalSeverity = "none",
            audioAllowed = false,
            hapticAllowed = false,
            reasonCodes = reasons,
        )
        return QualitativeLaneOutput(
            observationCode = if (observed) "LOOKAHEAD_OBSERVED_UNVERIFIED" else "UNKNOWN",
            position = position,
            alert = alert,
        )
    }
}
