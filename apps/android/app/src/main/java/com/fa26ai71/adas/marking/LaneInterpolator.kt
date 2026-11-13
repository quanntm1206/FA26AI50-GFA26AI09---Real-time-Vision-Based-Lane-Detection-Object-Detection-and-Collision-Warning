package com.fa26ai71.adas.marking

import kotlin.math.roundToInt

/**
 * HUD-only display of lanes between two lane results (amendment 2, `lane_smooth=v2`). Never used for warnings, lane events or the
 * ego corridor. Keeps the last two real results r0 (at t0) and r1 (at t1); at frame time t the display is r0 moving toward r1 with
 * fraction f = clamp((t - t1) / (t1 - t0), 0, 1), so it lags one lane interval and reaches r1 when the next result is due. Lanes are
 * matched like [LaneSmoother] (greedy best mean |dx| <= [matchPx], each r0 lane used once). Matched lanes keep the rows of r1 with
 * x = x0 + f * (x1 - x0) on rows r0 also has, else x1; unmatched r1 lanes are shown as r1; unmatched r0 lanes are not shown.
 */
class LaneInterpolator(private val matchPx: Float = 70f) {
    private var r0: List<List<Pair<Float, Float>>>? = null
    private var t0 = 0L
    private var r1: List<List<Pair<Float, Float>>>? = null
    private var t1 = 0L

    /** A new real lane result at time [tMs]. */
    @Synchronized
    fun push(lanes: List<List<Pair<Float, Float>>>, tMs: Long) {
        r0 = r1
        t0 = t1
        r1 = lanes
        t1 = tMs
    }

    /** Lanes to draw at frame time [tMs]. */
    @Synchronized
    fun at(tMs: Long): List<List<Pair<Float, Float>>> {
        val b = r1 ?: return emptyList()
        val a = r0 ?: return b
        val f = if (t1 == t0) 1f else ((tMs - t1).toFloat() / (t1 - t0).toFloat()).coerceIn(0f, 1f)
        val used = BooleanArray(a.size)
        return b.map { ln ->
            var best = -1
            var bestD = Float.MAX_VALUE
            for ((j, p) in a.withIndex()) {
                if (used[j]) continue
                val d = LaneSmoother.meanDx(ln, p) ?: continue
                if (d < bestD) { bestD = d; best = j }
            }
            if (best < 0 || bestD > matchPx) return@map ln
            used[best] = true
            val x0 = a[best].associate { (x, y) -> y.roundToInt() to x }
            ln.map { (x1, y) -> x0[y.roundToInt()]?.let { xo -> (xo + f * (x1 - xo)) to y } ?: (x1 to y) }
        }
    }

    @Synchronized
    fun reset() {
        r0 = null
        t0 = 0L
        r1 = null
        t1 = 0L
    }
}
