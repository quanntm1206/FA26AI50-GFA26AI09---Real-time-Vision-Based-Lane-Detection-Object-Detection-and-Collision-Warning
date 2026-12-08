package com.fa26ai71.adas.core

import com.fa26ai71.adas.contracts.LaneAlert
import com.fa26ai71.adas.contracts.LanePositionEstimate
import kotlin.math.abs
import kotlin.math.floor

data class LaneWarningConfig(
    val approachClearanceM: Double = 0.15,
    val approachTlcS: Double = 2.0,
    val approachHoldS: Double = 0.5,
    val intrusionThresholdM: Double = 0.05,
    val intrusionHoldS: Double = 0.3,
    val severeIntrusionM: Double = 0.20,
    val recoveryHoldS: Double = 0.5,
    val numericUncertaintyMaxM: Double = 0.10,
) {
    init {
        require(
            listOf(
                approachClearanceM,
                approachTlcS,
                approachHoldS,
                intrusionThresholdM,
                intrusionHoldS,
                severeIntrusionM,
                recoveryHoldS,
                numericUncertaintyMaxM,
            ).all { it >= 0.0 },
        )
    }
}

class LaneWarningStateMachine(
    private val config: LaneWarningConfig = LaneWarningConfig(),
) {
    private var state = "UNKNOWN"
    private var candidate: String? = null
    private var candidateSinceNs: Long? = null
    private var recoverySinceNs: Long? = null
    private var lastSide: String? = null
    private var lastTimestampNs: Long? = null

    fun update(estimate: LanePositionEstimate, legalSeverity: String = "none"): LanePositionEstimate {
        lastTimestampNs?.let { require(estimate.timestampNs >= it) { "timestamps must be monotonic" } }
        lastTimestampNs = estimate.timestampNs

        if (estimate.state == "UNKNOWN" || (estimate.leftClearanceM == null && estimate.rightClearanceM == null)) {
            state = "UNKNOWN"
            lastSide = null
            recoverySinceNs = null
            clearCandidate()
            return estimate.copy(state = state)
        }

        val intrusions = mapOf(
            "left" to (estimate.leftIntrusionM ?: 0.0),
            "right" to (estimate.rightIntrusionM ?: 0.0),
        )
        val severeSide = intrusions.maxBy { it.value }.key
        if (intrusions.getValue(severeSide) > config.severeIntrusionM || legalSeverity == "opposite_direction") {
            state = "SEVERE"
            lastSide = severeSide
            recoverySinceNs = null
            clearCandidate()
            return estimate.copy(state = state)
        }

        val intrusionSide = listOf("left", "right")
            .firstOrNull { intrusions.getValue(it) > config.intrusionThresholdM }
        if (intrusionSide != null) {
            val next = "INTRUDING_${intrusionSide.uppercase()}"
            if (candidateHeld(next, estimate.timestampNs, config.intrusionHoldS)) {
                state = next
                lastSide = intrusionSide
            }
            recoverySinceNs = null
            return estimate.copy(state = state)
        }

        val seriousStates = setOf("INTRUDING_LEFT", "INTRUDING_RIGHT", "SEVERE", "RECOVERING")
        val movingInward =
            (lastSide == "left" && estimate.lateralVelocityMps != null && estimate.lateralVelocityMps < 0.0) ||
                (lastSide == "right" && estimate.lateralVelocityMps != null && estimate.lateralVelocityMps > 0.0)
        val centeredGeometry = estimate.centerOffsetM != null &&
            abs(estimate.centerOffsetM) <= config.approachClearanceM &&
            (estimate.leftClearanceM == null || estimate.leftClearanceM >= config.approachClearanceM) &&
            (estimate.rightClearanceM == null || estimate.rightClearanceM >= config.approachClearanceM)

        if (state in seriousStates) {
            if (state != "RECOVERING" && movingInward) {
                state = "RECOVERING"
                recoverySinceNs = estimate.timestampNs
                clearCandidate()
                return estimate.copy(state = state)
            }
            if (state == "RECOVERING") {
                val since = recoverySinceNs ?: estimate.timestampNs.also { recoverySinceNs = it }
                if (centeredGeometry && estimate.timestampNs - since >= secondsToNanos(config.recoveryHoldS)) {
                    state = "CENTERED"
                    lastSide = null
                    recoverySinceNs = null
                }
                return estimate.copy(state = state)
            }
        }

        var approachSide = listOf("left", "right").firstOrNull { side ->
            val clearance = if (side == "left") estimate.leftClearanceM else estimate.rightClearanceM
            clearance != null && clearance < config.approachClearanceM
        }
        if (approachSide == null && estimate.timeToLaneCrossingS != null &&
            estimate.timeToLaneCrossingS < config.approachTlcS
        ) {
            approachSide = when {
                (estimate.lateralVelocityMps ?: 0.0) > 0.0 -> "left"
                (estimate.lateralVelocityMps ?: 0.0) < 0.0 -> "right"
                else -> null
            }
        }
        if (approachSide != null) {
            val next = "APPROACHING_${approachSide.uppercase()}"
            if (candidateHeld(next, estimate.timestampNs, config.approachHoldS)) {
                state = next
                lastSide = approachSide
            }
            return estimate.copy(state = state)
        }

        state = "CENTERED"
        lastSide = null
        recoverySinceNs = null
        clearCandidate()
        return estimate.copy(state = state)
    }

    private fun candidateHeld(next: String, timestampNs: Long, holdSeconds: Double): Boolean {
        if (candidate != next) {
            candidate = next
            candidateSinceNs = timestampNs
            return false
        }
        return timestampNs - requireNotNull(candidateSinceNs) >= secondsToNanos(holdSeconds)
    }

    private fun clearCandidate() {
        candidate = null
        candidateSinceNs = null
    }

    private fun secondsToNanos(seconds: Double): Long = (seconds * 1_000_000_000.0).toLong()
}

object LaneAlertBuilder {
    fun build(
        estimate: LanePositionEstimate,
        legalSeverity: String = "none",
        speedMps: Double? = null,
        speedReliable: Boolean = false,
        config: LaneWarningConfig = LaneWarningConfig(),
    ): LaneAlert {
        require(speedMps == null || speedMps >= 0.0)
        val severity = when (estimate.state) {
            "UNKNOWN" -> "unknown"
            "CENTERED" -> "centered"
            "APPROACHING_LEFT", "APPROACHING_RIGHT" -> "approaching"
            "INTRUDING_LEFT", "INTRUDING_RIGHT" -> "intruding"
            "SEVERE" -> "severe"
            "RECOVERING" -> "recovering"
            else -> error("unsupported lane state")
        }
        val side = when {
            estimate.state.endsWith("_LEFT") -> "left"
            estimate.state.endsWith("_RIGHT") -> "right"
            (estimate.leftIntrusionM ?: 0.0) > 0.0 &&
                (estimate.leftIntrusionM ?: 0.0) >= (estimate.rightIntrusionM ?: 0.0) -> "left"
            (estimate.rightIntrusionM ?: 0.0) > 0.0 -> "right"
            estimate.centerOffsetM != null && estimate.centerOffsetM > 0.0 -> "left"
            estimate.centerOffsetM != null && estimate.centerOffsetM < 0.0 -> "right"
            else -> null
        }
        val intrusionCm = when (side) {
            "left" -> estimate.leftIntrusionM?.times(100.0)
            "right" -> estimate.rightIntrusionM?.times(100.0)
            else -> null
        }
        val reasons = estimate.reasonCodes.toMutableList()
        val numericAllowed = estimate.correctionToCenterM != null &&
            estimate.uncertaintyM != null &&
            estimate.uncertaintyM <= config.numericUncertaintyMaxM
        val correctionDirection = if (numericAllowed && estimate.correctionToCenterM != 0.0) {
            if (estimate.correctionToCenterM!! > 0.0) "left" else "right"
        } else {
            null
        }
        val correctionCm = if (correctionDirection == null) {
            null
        } else {
            floor(abs(estimate.correctionToCenterM!!) * 100.0 / 5.0 + 0.5).toInt() * 5
        }
        if (estimate.correctionToCenterM != null && !numericAllowed) {
            reasons += "NUMERIC_OUTPUT_SUPPRESSED"
        }

        val urgent = severity == "intruding" || severity == "severe" ||
            legalSeverity == "solid" || legalSeverity == "opposite_direction"
        val speedGate = speedReliable && speedMps != null && speedMps >= 15.0 / 3.6
        return LaneAlert(
            side = side,
            positionSeverity = severity,
            legalSeverity = legalSeverity,
            intrusionCm = intrusionCm,
            correctionDirection = correctionDirection,
            correctionCmRounded = correctionCm,
            audioAllowed = urgent && speedGate,
            hapticAllowed = urgent && speedGate,
            reasonCodes = reasons.distinct(),
        )
    }
}
