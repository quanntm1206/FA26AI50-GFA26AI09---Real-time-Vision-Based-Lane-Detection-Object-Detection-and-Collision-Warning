package com.fa26ai71.adas.sensors

import kotlin.math.abs

data class MountDelta(
    val pitchDeg: Double,
    val rollDeg: Double,
    val timestampNs: Long,
) {
    fun isStable(maxDeltaDeg: Double): Boolean {
        require(maxDeltaDeg >= 0.0)
        return abs(pitchDeg) <= maxDeltaDeg && abs(rollDeg) <= maxDeltaDeg
    }
}

class MountStabilityTracker {
    private var current: Triple<Double, Double, Long>? = null
    private var reference: Triple<Double, Double, Long>? = null

    @Synchronized
    fun update(pitchDeg: Double, rollDeg: Double, timestampNs: Long) {
        require(pitchDeg.isFinite() && rollDeg.isFinite())
        require(timestampNs >= 0L)
        current = Triple(pitchDeg, rollDeg, timestampNs)
    }

    @Synchronized
    fun captureReference(): Boolean {
        val value = current ?: return false
        reference = value
        return true
    }

    @Synchronized
    fun delta(): MountDelta? {
        val value = current ?: return null
        val baseline = reference ?: return null
        return MountDelta(
            pitchDeg = value.first - baseline.first,
            rollDeg = value.second - baseline.second,
            timestampNs = value.third,
        )
    }
}
