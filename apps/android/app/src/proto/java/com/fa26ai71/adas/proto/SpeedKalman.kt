package com.fa26ai71.adas.proto

import kotlin.math.max

/**
 * 1-D speed Kalman filter. State x = [v, b] (m/s, m/s2).
 * Exact port of adas_baselines.risk.speed_fusion.SpeedKalman.
 */
class SpeedKalman(
    private val qAcc: Double,
    private val qBias: Double,
    private val rGps: Double,
    v0: Double? = null,
    p0: Pair<Double, Double> = 25.0 to 0.04,
) {
    private val p0v = p0.first
    private val p0b = p0.second
    private var x: DoubleArray? = null
    private var p: Array<DoubleArray>? = null

    init {
        if (v0 != null) init(v0)
    }

    private fun init(v: Double) {
        x = doubleArrayOf(max(0.0, v), 0.0)
        p = arrayOf(
            doubleArrayOf(p0v, 0.0),
            doubleArrayOf(0.0, p0b),
        )
    }

    fun speed(): Double? = x?.get(0)
    fun bias(): Double? = x?.get(1)
    fun p00(): Double? = p?.get(0)?.get(0)

    fun predict(aMeas: Double, dt: Double) {
        val state = x ?: return
        val cov = p ?: return
        if (dt <= 0.0) return
        val a = aMeas
        val v = state[0]
        val b = state[1]
        state[0] = max(0.0, v + (a - b) * dt)
        val f00 = 1.0
        val f01 = -dt
        val f10 = 0.0
        val f11 = 1.0
        val p00 = cov[0][0]
        val p01 = cov[0][1]
        val p10 = cov[1][0]
        val p11 = cov[1][1]
        val n00 = f00 * (f00 * p00 + f01 * p10) + f01 * (f00 * p01 + f01 * p11)
        val n01 = f00 * (f10 * p00 + f11 * p10) + f01 * (f10 * p01 + f11 * p11)
        val n10 = f10 * (f00 * p00 + f01 * p10) + f11 * (f00 * p01 + f01 * p11)
        val n11 = f10 * (f10 * p00 + f11 * p10) + f11 * (f10 * p01 + f11 * p11)
        val q00 = (qAcc * dt) * (qAcc * dt)
        val q11 = (qBias * qBias) * dt
        cov[0][0] = n00 + q00
        cov[0][1] = n01
        cov[1][0] = n10
        cov[1][1] = n11 + q11
    }

    fun update(z: Double, r: Double? = null) {
        if (x == null || p == null) {
            init(z)
            return
        }
        val state = x!!
        val cov = p!!
        val rUse = r ?: rGps
        val s = cov[0][0] + rUse
        if (s <= 0.0) return
        val k0 = cov[0][0] / s
        val k1 = cov[1][0] / s
        val innov = z - state[0]
        state[0] = max(0.0, state[0] + k0 * innov)
        state[1] = state[1] + k1 * innov
        val p00 = cov[0][0]
        val p01 = cov[0][1]
        val p10 = cov[1][0]
        val p11 = cov[1][1]
        cov[0][0] = (1.0 - k0) * p00
        cov[0][1] = (1.0 - k0) * p01
        cov[1][0] = -k1 * p00 + p10
        cov[1][1] = -k1 * p01 + p11
    }
}
