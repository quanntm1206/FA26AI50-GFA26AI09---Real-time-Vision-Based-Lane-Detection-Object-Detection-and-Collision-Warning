package com.fa26ai71.adas.marking

import kotlin.math.abs

/**
 * lane_smooth=v3 (app_fps_protocol_v1 amendment 4, L2): the lane model parameters are tracked over time with a Kalman filter
 * (McCall & Trivedi, IEEE T-ITS 2006, doi:10.1109/tits.2006.869595) instead of matching and averaging polylines like [LaneSmoother].
 * The input is the cleaner's fitted curve of each lane ([LaneCleaner.cleanImageCurves], image pixels; row-anchor output is quantised
 * per row, Qin et al., TPAMI, doi:10.1109/TPAMI.2022.3182097, so the curve is the lane), the output is the filtered curves sampled
 * every 10 px of y ([LaneCurve.sample]). v1 / v2 ([LaneSmoother]) are not touched.
 *
 * Slots: ego-L, ego-R, adj-L, adj-R. A result's curves are assigned by x at y_ref = cropTop + [yRefFrac] * cropH (as scripts/phone/
 * score_g3_frame.py): x < image centre = left, else right; nearest to the centre of each side = ego, the next one = adj, further
 * curves are ignored, as are curves that do not cover y_ref. Each slot keeps one constant-position Kalman filter per coefficient
 * (c0, c1, c2; process noise [PROCESS_NOISE], measurement noise [MEASUREMENT_NOISE], px^2 per lane result, a new track starts with
 * P = R), a far end yMin and a near end yMax.
 *  - Gate: a measurement whose x at y_ref is more than [gatePx] from the slot's prediction is not used. It starts a new track
 *    (replacing the slot) only when the previous result of that slot was also gated out and is within [gatePx] of this one at y_ref
 *    (2 consecutive consistent results); otherwise it is only remembered and the slot is held.
 *  - Length: the far end yMin moves toward the measurement's by [shrinkRate] (shorter) or [growRate] (longer) of the difference per
 *    result, never at once; the near end yMax is the latest measurement's.
 *  - Hold: a slot without an accepted measurement is held (prediction = state) up to [holdMs] after its last accepted one, then dropped.
 *    Every slot yields at most one output lane: there are never duplicates.
 * Mirrored in scripts/phone/lane_mirror.py (LaneSmootherV3Mirror).
 */
class LaneSmootherV3(
    private val holdMs: Long = 400L,
    private val growRate: Float = 0.3f,
    private val shrinkRate: Float = 0.3f,
    private val gatePx: Float = 60f,
    private val yRefFrac: Float = 0.85f,
) {
    /** State of one slot: coefficients, their variances, ends of the lane, time of the last accepted measurement, gated-out candidate. */
    private class Slot(val c: DoubleArray, val p: DoubleArray, var yMin: Double, var yMax: Double, var lastSeenMs: Long) {
        var pending: LaneCurve? = null
    }

    // smooth() runs on the lane thread, reset() from AdasPipeline.clear() on another one: both synchronized
    private val slots = arrayOfNulls<Slot>(SLOTS)

    /** Lanes of this result, sampled every 10 px, one per live slot in slot order (ego-L, ego-R, adj-L, adj-R). Image pixels. */
    fun smooth(curves: List<LaneCurve>, tMs: Long, imageW: Float, cropTop: Float, cropH: Float): List<List<Pair<Float, Float>>> =
        smoothCurves(curves, tMs, imageW, cropTop, cropH).map { it.sample() }.filter { it.isNotEmpty() }

    /** Same as [smooth] before sampling: the filtered curve of every live slot, in slot order. */
    @Synchronized
    fun smoothCurves(curves: List<LaneCurve>, tMs: Long, imageW: Float, cropTop: Float, cropH: Float): List<LaneCurve> {
        val yRef = cropTop.toDouble() + yRefFrac.toDouble() * cropH.toDouble()
        val meas = assign(curves, imageW.toDouble() / 2.0, yRef)
        val gate = gatePx.toDouble()
        for (i in 0 until SLOTS) {
            var s = slots[i]
            if (s != null && tMs - s.lastSeenMs > holdMs) { s = null; slots[i] = null }
            val m = meas[i]
            if (s == null) {
                if (m != null) slots[i] = newSlot(m, tMs)
                continue
            }
            for (k in 0 until 3) s.p[k] += PROCESS_NOISE[k]
            if (m == null) { s.pending = null; continue }
            val mx = m.x(yRef)
            if (abs(mx - xOf(s, yRef)) <= gate) {
                s.pending = null
                val z = doubleArrayOf(m.c0, m.c1, m.c2)
                for (k in 0 until 3) {
                    val gain = s.p[k] / (s.p[k] + MEASUREMENT_NOISE[k])
                    s.c[k] += gain * (z[k] - s.c[k])
                    s.p[k] *= 1.0 - gain
                }
                val rate = (if (m.yMin > s.yMin) shrinkRate else growRate).toDouble()
                s.yMin += rate * (m.yMin - s.yMin)
                s.yMax = m.yMax
                if (s.yMin > s.yMax) s.yMin = s.yMax
                s.lastSeenMs = tMs
            } else {
                val pend = s.pending
                if (pend != null && abs(mx - pend.x(yRef)) <= gate) slots[i] = newSlot(m, tMs) else s.pending = m
            }
        }
        return slots.filterNotNull().map { LaneCurve(it.c[0], it.c[1], it.c[2], it.yMin, it.yMax) }
    }

    @Synchronized
    fun reset() { slots.fill(null) }

    private fun newSlot(m: LaneCurve, tMs: Long) =
        Slot(doubleArrayOf(m.c0, m.c1, m.c2), MEASUREMENT_NOISE.copyOf(), m.yMin, m.yMax, tMs)

    private fun xOf(s: Slot, y: Double): Double {
        val t = (y - LaneCurve.YC) / LaneCurve.YS
        return s.c[0] + s.c[1] * t + s.c[2] * t * t
    }

    /** Slot measurements [ego-L, ego-R, adj-L, adj-R] (null = none) of this result. */
    private fun assign(curves: List<LaneCurve>, centreX: Double, yRef: Double): Array<LaneCurve?> {
        val left = ArrayList<Pair<Double, LaneCurve>>()
        val right = ArrayList<Pair<Double, LaneCurve>>()
        for (c in curves) {
            if (yRef < c.yMin || yRef > c.yMax) continue
            val x = c.x(yRef)
            if (x.isNaN()) continue
            if (x < centreX) left.add(x to c) else right.add(x to c)
        }
        left.sortByDescending { it.first }   // nearest to the centre first; stable
        right.sortBy { it.first }
        return arrayOf(left.getOrNull(0)?.second, right.getOrNull(0)?.second, left.getOrNull(1)?.second, right.getOrNull(1)?.second)
    }

    companion object {
        const val SLOTS = 4
        const val EGO_L = 0
        const val EGO_R = 1
        const val ADJ_L = 2
        const val ADJ_R = 3
        /** Process noise per lane result of (c0, c1, c2), px^2. */
        val PROCESS_NOISE = doubleArrayOf(4.0, 2.0, 1.0)
        /** Measurement noise of (c0, c1, c2), px^2. */
        val MEASUREMENT_NOISE = doubleArrayOf(25.0, 16.0, 9.0)
    }
}
