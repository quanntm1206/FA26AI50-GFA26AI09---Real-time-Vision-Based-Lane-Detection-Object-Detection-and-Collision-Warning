package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.LaneAlert
import com.fa26ai71.adas.runtime.RuntimeReadiness

data class WarningPresentation(
    val visualAllowed: Boolean,
    val showNumericCorrection: Boolean,
    val correctionDirection: String?,
    val correctionCmRounded: Int?,
    val audioTriggered: Boolean,
    val hapticTriggered: Boolean,
    val reasonCodes: List<String>,
    val timestampNs: Long,
)

class WarningPresentationGate(
    private val numericPeriodNs: Long = 500_000_000L,
    private val cueCooldownNs: Long = 2_000_000_000L,
) {
    private var lastTimestampNs: Long? = null
    private var lastNumericTimestampNs: Long? = null
    private var lastCueTimestampNs: Long? = null
    private var lastCueSeverityRank = 0

    init {
        require(numericPeriodNs > 0L)
        require(cueCooldownNs >= 0L)
    }

    fun present(alert: LaneAlert, readiness: RuntimeReadiness, timestampNs: Long): WarningPresentation {
        require(timestampNs >= 0L)
        lastTimestampNs?.let { require(timestampNs >= it) { "timestamps must be monotonic" } }
        lastTimestampNs = timestampNs
        val reasons = (alert.reasonCodes + readiness.reasonCodes).toMutableList()
        if (!readiness.metricWarningsAllowed) {
            reasons += "METRIC_WARNING_SUPPRESSED"
            return WarningPresentation(
                visualAllowed = false,
                showNumericCorrection = false,
                correctionDirection = null,
                correctionCmRounded = null,
                audioTriggered = false,
                hapticTriggered = false,
                reasonCodes = reasons.distinct(),
                timestampNs = timestampNs,
            )
        }

        val hasNumeric = alert.correctionDirection != null && alert.correctionCmRounded != null
        val numericDue = lastNumericTimestampNs == null || timestampNs - lastNumericTimestampNs!! >= numericPeriodNs
        val showNumeric = hasNumeric && numericDue
        if (showNumeric) {
            lastNumericTimestampNs = timestampNs
        } else if (hasNumeric) {
            reasons += "NUMERIC_RATE_LIMITED"
        }

        val severityRank = when (alert.positionSeverity) {
            "severe" -> 3
            "intruding" -> 2
            "approaching" -> 1
            else -> 0
        }
        val cooldownElapsed = lastCueTimestampNs == null || timestampNs - lastCueTimestampNs!! >= cueCooldownNs
        val escalated = severityRank > lastCueSeverityRank
        val cueDue = cooldownElapsed || escalated
        val audio = alert.audioAllowed && cueDue
        val haptic = alert.hapticAllowed && cueDue
        if (audio || haptic) {
            lastCueTimestampNs = timestampNs
            lastCueSeverityRank = severityRank
        } else if (alert.audioAllowed || alert.hapticAllowed) {
            reasons += "CUE_COOLDOWN_ACTIVE"
        }

        return WarningPresentation(
            visualAllowed = true,
            showNumericCorrection = showNumeric,
            correctionDirection = alert.correctionDirection.takeIf { showNumeric },
            correctionCmRounded = alert.correctionCmRounded.takeIf { showNumeric },
            audioTriggered = audio,
            hapticTriggered = haptic,
            reasonCodes = reasons.distinct(),
            timestampNs = timestampNs,
        )
    }
}
