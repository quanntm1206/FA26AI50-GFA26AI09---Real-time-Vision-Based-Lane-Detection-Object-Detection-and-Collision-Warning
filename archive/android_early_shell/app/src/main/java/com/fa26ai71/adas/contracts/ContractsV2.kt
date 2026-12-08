package com.fa26ai71.adas.contracts

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement

const val CONTRACT_VERSION_V2 = "2.0"

@Serializable
data class RangeAuxEstimate(
    @SerialName("track_id") val trackId: String,
    @SerialName("broad_class") val broadClass: String,
    @SerialName("size_family") val sizeFamily: String? = null,
    @SerialName("size_family_confidence") val sizeFamilyConfidence: Double? = null,
    @SerialName("dimensions_m") val dimensionsM: List<Double>? = null,
    @SerialName("dimensions_sigma_m") val dimensionsSigmaM: List<Double>? = null,
    @SerialName("yaw_deg") val yawDeg: Double? = null,
    @SerialName("yaw_sigma_deg") val yawSigmaDeg: Double? = null,
    @SerialName("contact_point_px") val contactPointPx: List<Double>? = null,
    @SerialName("contact_point_sigma_px") val contactPointSigmaPx: Double? = null,
    @SerialName("timestamp_ns") val timestampNs: Long,
) {
    init {
        require(trackId.isNotBlank()) { "track_id must not be blank" }
        require(broadClass in SUPPORTED_BROAD_CLASSES) { "unsupported broad_class" }
        require(sizeFamilyConfidence == null || sizeFamilyConfidence in 0.0..1.0)
        require(dimensionsM == null || dimensionsM.size == 3 && dimensionsM.all { it > 0.0 })
        require(dimensionsSigmaM == null || dimensionsSigmaM.size == 3 && dimensionsSigmaM.all { it >= 0.0 })
        require(contactPointPx == null || contactPointPx.size == 2)
        require(yawSigmaDeg == null || yawSigmaDeg >= 0.0)
        require(contactPointSigmaPx == null || contactPointSigmaPx >= 0.0)
        require(timestampNs >= 0L)
    }

    private companion object {
        val SUPPORTED_BROAD_CLASSES = setOf("person", "bicycle", "motorcycle", "car", "bus", "truck")
    }
}

@Serializable
data class GeometricRangeEstimate(
    @SerialName("track_id") val trackId: String,
    @SerialName("range_longitudinal_m") val rangeLongitudinalM: Double? = null,
    @SerialName("range_lateral_m") val rangeLateralM: Double? = null,
    @SerialName("range_sigma_m") val rangeSigmaM: Double? = null,
    @SerialName("size_range_m") val sizeRangeM: Double? = null,
    @SerialName("ground_plane_range_m") val groundPlaneRangeM: Double? = null,
    @SerialName("temporal_range_m") val temporalRangeM: Double? = null,
    @SerialName("valid_cues") val validCues: List<String> = emptyList(),
    val confidence: Double,
    val stale: Boolean,
    @SerialName("reason_codes") val reasonCodes: List<String> = emptyList(),
    @SerialName("timestamp_ns") val timestampNs: Long,
) {
    init {
        require(trackId.isNotBlank()) { "track_id must not be blank" }
        listOf(rangeLongitudinalM, rangeSigmaM, sizeRangeM, groundPlaneRangeM, temporalRangeM)
            .filterNotNull()
            .forEach { require(it > 0.0) { "range values must be positive" } }
        require(confidence in 0.0..1.0)
        require(timestampNs >= 0L)
    }
}

@Serializable
data class TrackLaneRelation(
    @SerialName("track_id") val trackId: String,
    val relation: String,
    @SerialName("lane_interval_m") val laneIntervalM: List<Double>? = null,
    @SerialName("current_lateral_interval_m") val currentLateralIntervalM: List<Double>? = null,
    @SerialName("predicted_lateral_interval_m") val predictedLateralIntervalM: List<Double>? = null,
    @SerialName("prediction_horizon_s") val predictionHorizonS: Double,
    @SerialName("freshness_ms") val freshnessMs: Double? = null,
    @SerialName("uncertainty_m") val uncertaintyM: Double? = null,
    @SerialName("reason_codes") val reasonCodes: List<String> = emptyList(),
    @SerialName("timestamp_ns") val timestampNs: Long,
) {
    init {
        require(trackId.isNotBlank()) { "track_id must not be blank" }
        require(relation in RELATIONS) { "unsupported relation" }
        listOfNotNull(laneIntervalM, currentLateralIntervalM, predictedLateralIntervalM).forEach { interval ->
            require(interval.size == 2 && interval.all { it.isFinite() } && interval[0] <= interval[1]) {
                "lateral intervals must be ordered finite [minimum, maximum] pairs"
            }
        }
        require(predictionHorizonS.isFinite() && predictionHorizonS >= 0.0)
        require(freshnessMs == null || freshnessMs.isFinite() && freshnessMs >= 0.0)
        require(uncertaintyM == null || uncertaintyM.isFinite() && uncertaintyM >= 0.0)
        require(timestampNs >= 0L)
    }

    private companion object {
        val RELATIONS = setOf("SAME_LANE", "ADJACENT", "CUT_IN", "OUTSIDE_COVERAGE", "UNKNOWN")
    }
}

@Serializable
data class LanePositionEstimate(
    @SerialName("lane_width_m") val laneWidthM: Double? = null,
    @SerialName("center_offset_m") val centerOffsetM: Double? = null,
    @SerialName("left_clearance_m") val leftClearanceM: Double? = null,
    @SerialName("right_clearance_m") val rightClearanceM: Double? = null,
    @SerialName("left_intrusion_m") val leftIntrusionM: Double? = null,
    @SerialName("right_intrusion_m") val rightIntrusionM: Double? = null,
    @SerialName("correction_to_center_m") val correctionToCenterM: Double? = null,
    @SerialName("heading_error_deg") val headingErrorDeg: Double? = null,
    @SerialName("lateral_velocity_mps") val lateralVelocityMps: Double? = null,
    @SerialName("time_to_lane_crossing_s") val timeToLaneCrossingS: Double? = null,
    @SerialName("uncertainty_m") val uncertaintyM: Double? = null,
    val state: String,
    @SerialName("reason_codes") val reasonCodes: List<String> = emptyList(),
    @SerialName("timestamp_ns") val timestampNs: Long,
) {
    init {
        require(laneWidthM == null || laneWidthM > 0.0)
        require(leftIntrusionM == null || leftIntrusionM >= 0.0)
        require(rightIntrusionM == null || rightIntrusionM >= 0.0)
        require(timeToLaneCrossingS == null || timeToLaneCrossingS >= 0.0)
        require(uncertaintyM == null || uncertaintyM >= 0.0)
        require(state in VALID_STATES) { "unsupported lane state" }
        require(timestampNs >= 0L)
    }

    private companion object {
        val VALID_STATES = setOf(
            "UNKNOWN",
            "CENTERED",
            "APPROACHING_LEFT",
            "APPROACHING_RIGHT",
            "INTRUDING_LEFT",
            "INTRUDING_RIGHT",
            "SEVERE",
            "RECOVERING",
        )
    }
}

@Serializable
data class LaneAlert(
    val side: String? = null,
    @SerialName("position_severity") val positionSeverity: String,
    @SerialName("legal_severity") val legalSeverity: String,
    @SerialName("intrusion_cm") val intrusionCm: Double? = null,
    @SerialName("correction_direction") val correctionDirection: String? = null,
    @SerialName("correction_cm_rounded") val correctionCmRounded: Int? = null,
    @SerialName("audio_allowed") val audioAllowed: Boolean,
    @SerialName("haptic_allowed") val hapticAllowed: Boolean,
    @SerialName("reason_codes") val reasonCodes: List<String> = emptyList(),
) {
    init {
        require(side == null || side == "left" || side == "right")
        require(correctionDirection == null || correctionDirection == "left" || correctionDirection == "right")
        require(intrusionCm == null || intrusionCm >= 0.0)
        require(correctionCmRounded == null || correctionCmRounded >= 0 && correctionCmRounded % 5 == 0)
    }
}

@Serializable
data class FrameRecordV2(
    @SerialName("frame_id") val frameId: String,
    @SerialName("timestamp_ns") val timestampNs: Long,
    val lanes: JsonElement? = null,
    val detections: List<JsonElement> = emptyList(),
    val depth: JsonElement? = null,
    val risk: JsonElement? = null,
    val timing: JsonElement? = null,
    @SerialName("range_aux_estimates") val rangeAuxEstimates: List<RangeAuxEstimate> = emptyList(),
    @SerialName("geometric_ranges") val geometricRanges: List<GeometricRangeEstimate> = emptyList(),
    @SerialName("track_lane_relations") val trackLaneRelations: List<TrackLaneRelation> = emptyList(),
    @SerialName("lane_position") val lanePosition: LanePositionEstimate? = null,
    @SerialName("lane_alert") val laneAlert: LaneAlert? = null,
    @SerialName("contract_version") val contractVersion: String = CONTRACT_VERSION_V2,
) {
    init {
        require(frameId.isNotBlank()) { "frame_id must not be blank" }
        require(timestampNs >= 0L)
        require(contractVersion == CONTRACT_VERSION_V2) { "unsupported contract_version: $contractVersion" }
    }

    companion object {
        fun decodeStrict(source: String, json: Json = Json): FrameRecordV2 {
            val record = json.decodeFromString<FrameRecordV2>(source)
            require(record.contractVersion == CONTRACT_VERSION_V2) {
                "unsupported contract_version: ${record.contractVersion}"
            }
            return record
        }
    }
}
