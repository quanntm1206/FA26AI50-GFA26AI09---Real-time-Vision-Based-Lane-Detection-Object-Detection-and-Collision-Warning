package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Frame-to-frame smoothing of row-anchor student lanes in the live pipeline (app_fps_protocol_v1 amendment 1d; never in the bench,
 * whose images are unrelated). The student's x per row jitters by ~40 px (1640 scale) between 10 Hz frames on the A73 clip. Each new
 * lane is matched to the previous smoothed lane with the smallest mean |dx| over the rows both have (rows keyed by rounded y; the
 * student emits fixed row anchors); when that mean is <= [matchPx] the shared rows become alpha * x + (1 - alpha) * x_prev, other rows
 * pass through. Unmatched lanes pass through unchanged; a lane that disappears is not held. Coordinates are image pixels.
 */
class LaneSmoother(private val alpha: Float = 0.5f, private val matchPx: Float = 70f) {
    // smooth() runs on the lane thread, reset() from AdasPipeline.clear() on another thread (review 2026-11-12): both synchronized
    @Volatile private var prev: List<List<Pair<Float, Float>>> = emptyList()

    @Synchronized
    fun smooth(lanes: List<List<Pair<Float, Float>>>): List<List<Pair<Float, Float>>> {
        val used = BooleanArray(prev.size)
        val out = lanes.map { ln ->
            var best = -1
            var bestD = Float.MAX_VALUE
            for ((j, p) in prev.withIndex()) {
                if (used[j]) continue
                val d = meanDx(ln, p) ?: continue
                if (d < bestD) { bestD = d; best = j }
            }
            if (best < 0 || bestD > matchPx) return@map ln
            used[best] = true
            val px = prev[best].associate { (x, y) -> y.roundToInt() to x }
            ln.map { (x, y) -> px[y.roundToInt()]?.let { xp -> (alpha * x + (1 - alpha) * xp) to y } ?: (x to y) }
        }
        prev = out
        return out
    }

    @Synchronized
    fun reset() { prev = emptyList() }

    companion object {
        /** Mean |dx| over rows (rounded y) present in both lanes; null with fewer than 2 shared rows. */
        fun meanDx(a: List<Pair<Float, Float>>, b: List<Pair<Float, Float>>): Float? {
            val bx = b.associate { (x, y) -> y.roundToInt() to x }
            var s = 0f
            var n = 0
            for ((x, y) in a) bx[y.roundToInt()]?.let { s += abs(x - it); n++ }
            return if (n >= 2) s / n else null
        }
    }
}
