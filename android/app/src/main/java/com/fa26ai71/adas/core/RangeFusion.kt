package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.GeometricRangeEstimate
import kotlin.math.abs
import kotlin.math.sqrt

data class RangeCue(
    val source: String,
    val longitudinalM: Double?,
    val sigmaM: Double?,
    val lateralM: Double? = null,
    val timestampNs: Long? = null,
    val reasonCodes: List<String> = emptyList(),
) {
    init {
        require(source.isNotBlank())
        require((longitudinalM == null) == (sigmaM == null))
        require(longitudinalM == null || longitudinalM > 0.0)
        require(sigmaM == null || sigmaM > 0.0)
        require(timestampNs == null || timestampNs >= 0L)
    }

    val valid: Boolean
        get() = longitudinalM != null && sigmaM != null
}

object RangeFusion {
    fun fuse(
        trackId: String,
        cues: List<RangeCue>,
        timestampNs: Long,
        maxAgeNs: Long = 300_000_000L,
        disagreementSigma: Double = 3.0,
    ): GeometricRangeEstimate {
        require(trackId.isNotBlank())
        require(timestampNs >= 0L)
        require(maxAgeNs >= 0L)
        require(disagreementSigma > 0.0)

        val reasons = cues.flatMapTo(mutableListOf()) { it.reasonCodes }
        var staleValid = false
        val fresh = cues.filter { cue ->
            when {
                !cue.valid -> false
                cue.timestampNs != null && timestampNs - cue.timestampNs > maxAgeNs -> {
                    staleValid = true
                    reasons += "STALE_CUE_IGNORED"
                    false
                }
                cue.timestampNs != null && cue.timestampNs > timestampNs -> {
                    reasons += "FUTURE_CUE_IGNORED"
                    false
                }
                else -> true
            }
        }

        val sizeRange = fresh.firstOrNull { it.source == "size" }?.longitudinalM
        val groundRange = fresh.firstOrNull { it.source == "ground_plane" }?.longitudinalM
        val temporalRange = fresh.firstOrNull { it.source == "temporal" }?.longitudinalM
        val validSources = fresh.map { it.source }

        if (fresh.isEmpty()) {
            reasons += "NO_VALID_RANGE_CUE"
            return emptyEstimate(
                trackId,
                timestampNs,
                sizeRange,
                groundRange,
                temporalRange,
                emptyList(),
                staleValid,
                reasons,
            )
        }

        fresh.forEachIndexed { index, left ->
            fresh.drop(index + 1).forEach { right ->
                val combinedSigma = sqrt(left.sigmaM!! * left.sigmaM + right.sigmaM!! * right.sigmaM)
                if (abs(left.longitudinalM!! - right.longitudinalM!!) > disagreementSigma * combinedSigma) {
                    reasons += "CUE_DISAGREEMENT_3SIGMA"
                    return emptyEstimate(
                        trackId,
                        timestampNs,
                        sizeRange,
                        groundRange,
                        temporalRange,
                        validSources,
                        false,
                        reasons,
                    )
                }
            }
        }

        val weightSum = fresh.sumOf { 1.0 / (it.sigmaM!! * it.sigmaM) }
        val longitudinal = fresh.sumOf { it.longitudinalM!! / (it.sigmaM!! * it.sigmaM) } / weightSum
        val sigma = sqrt(1.0 / weightSum)
        val lateralCues = fresh.filter { it.lateralM != null }
        val lateral = if (lateralCues.isEmpty()) {
            null
        } else {
            val lateralWeight = lateralCues.sumOf { 1.0 / (it.sigmaM!! * it.sigmaM) }
            lateralCues.sumOf { it.lateralM!! / (it.sigmaM!! * it.sigmaM) } / lateralWeight
        }

        return GeometricRangeEstimate(
            trackId = trackId,
            rangeLongitudinalM = longitudinal,
            rangeLateralM = lateral,
            rangeSigmaM = sigma,
            sizeRangeM = sizeRange,
            groundPlaneRangeM = groundRange,
            temporalRangeM = temporalRange,
            validCues = validSources,
            confidence = (1.0 / (1.0 + sigma)).coerceIn(0.0, 1.0),
            stale = false,
            reasonCodes = reasons.distinct(),
            timestampNs = timestampNs,
        )
    }

    private fun emptyEstimate(
        trackId: String,
        timestampNs: Long,
        sizeRangeM: Double?,
        groundRangeM: Double?,
        temporalRangeM: Double?,
        validCues: List<String>,
        stale: Boolean,
        reasons: List<String>,
    ) = GeometricRangeEstimate(
        trackId = trackId,
        sizeRangeM = sizeRangeM,
        groundPlaneRangeM = groundRangeM,
        temporalRangeM = temporalRangeM,
        validCues = validCues,
        confidence = 0.0,
        stale = stale,
        reasonCodes = reasons.distinct(),
        timestampNs = timestampNs,
    )
}
