package com.fa26ai71.adas.marking

import kotlin.math.floor

/**
 * Final fitted curve of one lane (app_fps_protocol_v1 amendment 4, L1 "curve-first lanes"). The row-anchor student outputs one x per
 * quantised row (Qin et al., TPAMI, doi:10.1109/TPAMI.2022.3182097), so the lane is represented by its fitted curve and the raw
 * polyline is not drawn: x(y) = c0 + c1 t + c2 t^2 with t = (y - [YC]) / [YS], valid for y in [[yMin], [yMax]] (yMin = far end,
 * smaller y; yMax = near end). The parametrisation is the one of [LaneCleaner]; the same constants apply to curves in CULane pixels
 * (as the cleaner fits them) and in image pixels ([toImage]). Mirrored in scripts/phone/lane_mirror.py (LaneCurveMirror).
 */
data class LaneCurve(val c0: Double, val c1: Double, val c2: Double, val yMin: Double, val yMax: Double) {
    /** x at row [y] (also outside [yMin, yMax]: the quadratic is extrapolated). */
    fun x(y: Double): Double {
        val t = (y - YC) / YS
        return c0 + c1 * t + c2 * t * t
    }

    /**
     * The curve as points (x, y) every [stepPx] of y from [yMax] up to [yMin] (decreasing y, the order of the lane points elsewhere).
     * The last point is [yMin] itself when it is not on the step grid, so the length of the lane is not quantised to the step. One point
     * when yMax == yMin; empty when yMax < yMin.
     */
    fun sample(stepPx: Float = 10f): List<Pair<Float, Float>> {
        require(stepPx > 0f) { "stepPx $stepPx" }
        if (yMax < yMin) return emptyList()
        val step = stepPx.toDouble()
        val n = floor((yMax - yMin) / step + GRID_EPS).toInt() + 1
        val out = ArrayList<Pair<Float, Float>>(n + 1)
        for (k in 0 until n) {
            val y = yMax - k * step
            out.add(x(y).toFloat() to y.toFloat())
        }
        if (yMax - (n - 1) * step - yMin > END_EPS) out.add(x(yMin).toFloat() to yMin.toFloat())
        return out
    }

    /**
     * The same curve after the pixel map x' = x * [sx] + [x0], y' = y * [sy] + [y0] (CULane pixels -> image pixels, as
     * [LaneCleaner.cleanImage]), again in the (YC, YS) parametrisation of the new y: with y' = YC + YS t', the old t is
     * a + b t' (b = 1 / sy, a = (YC (1 - sy) - y0) / (sy YS)), so the coefficients are exact, not refitted.
     */
    fun toImage(sx: Double, sy: Double, x0: Double = 0.0, y0: Double = 0.0): LaneCurve {
        require(sx > 0.0 && sy > 0.0) { "scale $sx, $sy" }
        val b = 1.0 / sy
        val a = (YC * (1.0 - sy) - y0) / (sy * YS)
        return LaneCurve(
            c0 = x0 + sx * (c0 + c1 * a + c2 * a * a),
            c1 = sx * (c1 * b + 2.0 * c2 * a * b),
            c2 = sx * c2 * b * b,
            yMin = yMin * sy + y0,
            yMax = yMax * sy + y0,
        )
    }

    companion object {
        /** Centre / scale of y of the quadratic (same as [LaneCleaner]): well-conditioned coefficients. */
        const val YC = 430.0
        const val YS = 100.0
        private const val GRID_EPS = 1e-9
        private const val END_EPS = 1e-6
    }
}
