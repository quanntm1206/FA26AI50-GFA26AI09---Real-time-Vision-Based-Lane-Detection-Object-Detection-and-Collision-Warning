package com.fa26ai71.adas.proto

import kotlin.math.sqrt

/** Forward-axis accel from largest-variance axis over recent samples, gravity-mean removed. */
class ForwardAccel(private val minSamples: Int = 200) {
    private val xs = ArrayList<Float>()
    private val ys = ArrayList<Float>()
    private val zs = ArrayList<Float>()
    private var axis: FloatArray? = null

    val ready: Boolean get() = axis != null

    fun add(x: Float, y: Float, z: Float) {
        xs += x; ys += y; zs += z
        // keep ~10s at 50 Hz = 500
        val maxKeep = 500
        if (xs.size > maxKeep) {
            xs.removeAt(0); ys.removeAt(0); zs.removeAt(0)
        }
        if (axis == null && xs.size >= minSamples) estimate()
    }

    private fun estimate() {
        val mx = xs.average().toFloat()
        val my = ys.average().toFloat()
        val mz = zs.average().toFloat()
        var vx = 0.0; var vy = 0.0; var vz = 0.0
        for (i in xs.indices) {
            val dx = xs[i] - mx; val dy = ys[i] - my; val dz = zs[i] - mz
            vx += dx * dx; vy += dy * dy; vz += dz * dz
        }
        axis = when {
            vx >= vy && vx >= vz -> floatArrayOf(1f, 0f, 0f)
            vy >= vx && vy >= vz -> floatArrayOf(0f, 1f, 0f)
            else -> floatArrayOf(0f, 0f, 1f)
        }
    }

    fun project(x: Float, y: Float, z: Float): Float? {
        val a = axis ?: return null
        val mx = xs.average().toFloat()
        val my = ys.average().toFloat()
        val mz = zs.average().toFloat()
        // remove gravity mean then project
        return (x - mx) * a[0] + (y - my) * a[1] + (z - mz) * a[2]
    }
}
