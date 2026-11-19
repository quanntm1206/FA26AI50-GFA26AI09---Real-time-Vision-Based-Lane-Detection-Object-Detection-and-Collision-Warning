package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Frame-to-frame smoothing of row-anchor student lanes in the live pipeline (app_fps_protocol_v1 amendment 1d; never in the bench,
 * whose images are unrelated). The student's x per row jitters by ~40 px (1640 scale) between 10 Hz frames on the A73 clip. Each new
 * lane is matched to the previous smoothed lane with the smallest mean |dx| over the rows both have (rows keyed by rounded y; the
 * student emits fixed row anchors); when that mean is <= [matchPx] the shared rows become alpha * x + (1 - alpha) * x_prev, other rows
 * pass through. Unmatched lanes pass through unchanged. Coordinates are image pixels.
 *
 * v2 = amendment 2 (`lane_smooth=v2`): a lane that no new lane matched is held for <= [holdMs] (0 = not held, as in v1), and a matched
 * lane's length grows at [growRate] per result (1 = as the model says, as in v1) while it shrinks at once. Points are only dropped,
 * never added.
 */
class LaneSmoother(
    private val alpha: Float = 0.5f,
    private val matchPx: Float = 70f,
    private val holdMs: Long = 0L,
    private val growRate: Float = 1f,
) {
    /** A previous output lane: its drawn points, when it was last matched or created, and the smallest y among the points. */
    private class Tracked(val points: List<Pair<Float, Float>>, val lastSeenMs: Long, val topY: Float)

    // smooth() runs on the lane thread, reset() from AdasPipeline.clear() on another thread (review 2026-11-12): both synchronized
    @Volatile private var prev: List<Tracked> = emptyList()

    @Synchronized
    fun smooth(lanes: List<List<Pair<Float, Float>>>, tMs: Long = 0L): List<List<Pair<Float, Float>>> {
        val used = BooleanArray(prev.size)
        val next = ArrayList<Tracked>(lanes.size)
        val out = lanes.map { ln ->
            var best = -1
            var bestD = Float.MAX_VALUE
            for ((j, p) in prev.withIndex()) {
                if (used[j]) continue
                val d = meanDx(ln, p.points) ?: continue
                if (d < bestD) { bestD = d; best = j }
            }
            if (best < 0 || bestD > matchPx) {
                next.add(Tracked(ln, tMs, topOf(ln)))
                return@map ln
            }
            used[best] = true
            val old = prev[best]
            val px = old.points.associate { (x, y) -> y.roundToInt() to x }
            var pts = ln.map { (x, y) -> px[y.roundToInt()]?.let { xp -> (alpha * x + (1 - alpha) * xp) to y } ?: (x to y) }
            var top = topOf(pts)
            if (growRate < 1f) {
                // shrinks at once, grows at growRate per result; only drops points the model did output
                if (top < old.topY) top = old.topY + growRate * (top - old.topY)
                pts = pts.filter { it.second >= top - 0.5f }
            }
            next.add(Tracked(pts, tMs, top))
            pts
        }
        val held = ArrayList<List<Pair<Float, Float>>>()
        if (holdMs > 0L) {
            for ((j, p) in prev.withIndex()) {
                if (used[j] || tMs - p.lastSeenMs > holdMs) continue
                held.add(p.points)
                next.add(p)
            }
        }
        prev = next
        return if (held.isEmpty()) out else out + held
    }

    @Synchronized
    fun reset() { prev = emptyList() }

    private fun topOf(pts: List<Pair<Float, Float>>): Float = pts.minOfOrNull { it.second } ?: Float.MAX_VALUE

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
