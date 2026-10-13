package com.fa26ai71.adas.proto

data class RangeSample(val tNs: Long, val rangeM: Double)

object TtcEstimator {
    /** TTC = range / closing_speed over >=0.5s window; null if opening. */
    fun ttc(history: List<RangeSample>, nowNs: Long, minWindowS: Double = 0.5): Double? {
        if (history.size < 2) return null
        val newest = history.last()
        val cutoff = nowNs - (minWindowS * 1e9).toLong()
        val old = history.firstOrNull { it.tNs <= cutoff } ?: history.first()
        val dt = (newest.tNs - old.tNs) / 1e9
        if (dt < minWindowS * 0.5) return null
        val dr = newest.rangeM - old.rangeM
        val closing = -dr / dt
        if (closing <= 1e-3) return null
        return (newest.rangeM / closing).coerceAtLeast(0.0)
    }
}
