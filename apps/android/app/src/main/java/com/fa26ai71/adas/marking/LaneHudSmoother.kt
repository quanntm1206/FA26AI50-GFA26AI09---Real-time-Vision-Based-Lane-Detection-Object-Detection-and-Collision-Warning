package com.fa26ai71.adas.marking

import kotlin.math.PI
import kotlin.math.abs

/**
 * lane_hud_smooth=on (app_fps_protocol_v1 amendment 5, HS): display-only smoothing of the lanes the HUD draws. Lane decisions (lead,
 * ego lane, lane events), lanes.csv and tracks.csv never see it. Input = the HUD lanes of the frame time (after [LaneInterpolator];
 * with lane_smooth=v1 the last lane result), image pixels, output = the lanes to draw.
 *
 * Slots as [LaneSmootherV3]: ego-L, ego-R, adj-L, adj-R by x at y_ref = cropTop + [yRefFrac] * cropH (x < image centre = left, nearest
 * to the centre = ego, the next = adj, further lanes and lanes that do not cover y_ref are ignored). Per slot and frame:
 *  1. fit x = c0 + c1 t + c2 t^2, t = (y - 430) / 100 (the parametrisation of [LaneCleaner]; least squares, a line below 5 points or
 *     [QUAD_MIN_SPAN] px of y) on the lane's points;
 *  2. sample the fit at [LEVELS] = 8 levels spread evenly from the lane's near end (largest y) to its far end;
 *  3. run a 1 Euro filter (Casiez, Roussel, Vogel, CHI 2012, doi:10.1145/2207676.2208639; [MIN_CUTOFF_HZ], [BETA], [D_CUTOFF_HZ]) on
 *     each level's x, one filter per level, frame time in seconds; the drawn lane = the filtered x at the sampled y.
 * A slot whose new x at y_ref is more than [RESET_PX] from the filtered lane (x at y_ref interpolated on the drawn samples) restarts
 * from the new lane at once (no slow slide across lanes). A slot without a lane is drawn as last drawn for up to [DROP_MS] after its last
 * lane, then dropped. Mirrored in scripts/phone/lane_mirror.py (LaneHudSmootherMirror).
 */
class LaneHudSmoother(
    private val minCutoffHz: Double = MIN_CUTOFF_HZ,
    private val beta: Double = BETA,
    private val dCutoffHz: Double = D_CUTOFF_HZ,
    private val resetPx: Double = RESET_PX,
    private val dropMs: Long = DROP_MS,
    private val yRefFrac: Double = Y_REF_FRAC,
) {
    /** The 1 Euro filter of BoxSmoother.kt (derivative of the raw signal low-passed at dCutoff; a call not after the previous returns it). */
    private class Euro(private val minCutoffHz: Double, private val beta: Double, private val dCutoffHz: Double) {
        private var started = false
        private var prevRaw = 0.0
        private var prevT = 0.0
        private var xHat = 0.0
        private var dxHat = 0.0

        fun filter(x: Double, tS: Double): Double {
            if (!started) {
                started = true
                prevRaw = x; prevT = tS; xHat = x; dxHat = 0.0
                return xHat
            }
            val dt = tS - prevT
            if (dt <= 0.0) return xHat
            val dx = (x - prevRaw) / dt
            dxHat += alpha(dCutoffHz, dt) * (dx - dxHat)
            val cutoff = minCutoffHz + beta * abs(dxHat)
            xHat += alpha(cutoff, dt) * (x - xHat)
            prevRaw = x
            prevT = tS
            return xHat
        }

        private fun alpha(cutoffHz: Double, dt: Double): Double {
            val tau = 1.0 / (2.0 * PI * cutoffHz)
            return 1.0 / (1.0 + tau / dt)
        }
    }

    /** One slot: a filter per level, the lane as last drawn ([ys] near -> far, [xs] filtered), time of the last lane it got. */
    private class Slot(val filters: Array<Euro>, var ys: DoubleArray, var xs: DoubleArray, var lastSeenMs: Long)

    private val slots = arrayOfNulls<Slot>(SLOTS)

    /**
     * Lanes to draw at frame time [tMs] (ms, the clock of [LaneInterpolator.at]) from the HUD [lanes]; one lane per live slot in slot
     * order (ego-L, ego-R, adj-L, adj-R). [imageW], [cropTop], [cropH] in image pixels (the lane crop of the pipeline).
     */
    @Synchronized
    fun smooth(
        lanes: List<List<Pair<Float, Float>>>,
        tMs: Long,
        imageW: Float,
        cropTop: Float,
        cropH: Float,
    ): List<List<Pair<Float, Float>>> {
        val yRef = cropTop.toDouble() + yRefFrac * cropH.toDouble()
        val meas = assign(lanes.mapNotNull { fitCurve(it) }, imageW.toDouble() / 2.0, yRef)
        val tS = tMs / 1000.0
        for (i in 0 until SLOTS) {
            var s = slots[i]
            if (s != null && tMs - s.lastSeenMs > dropMs) { s = null; slots[i] = null }
            val m = meas[i] ?: continue
            val cur = s
            if (cur == null || abs(m.x(yRef) - xAt(cur.ys, cur.xs, yRef)) > resetPx) {
                slots[i] = newSlot(m, tMs, tS)
                continue
            }
            val ys = levels(m)
            cur.xs = DoubleArray(LEVELS) { k -> cur.filters[k].filter(m.x(ys[k]), tS) }
            cur.ys = ys
            cur.lastSeenMs = tMs
        }
        return slots.filterNotNull().map { s -> List(LEVELS) { k -> s.xs[k].toFloat() to s.ys[k].toFloat() } }
    }

    /** Forgets every slot (new run / clear). */
    @Synchronized
    fun reset() { slots.fill(null) }

    private fun newSlot(m: LaneCurve, tMs: Long, tS: Double): Slot {
        val filters = Array(LEVELS) { Euro(minCutoffHz, beta, dCutoffHz) }
        val ys = levels(m)
        return Slot(filters, ys, DoubleArray(LEVELS) { k -> filters[k].filter(m.x(ys[k]), tS) }, tMs)
    }

    /** [LEVELS] y values from the near end (yMax) to the far end (yMin) of [m]. */
    private fun levels(m: LaneCurve): DoubleArray {
        val span = m.yMax - m.yMin
        return DoubleArray(LEVELS) { k -> m.yMax - span * k / (LEVELS - 1) }
    }

    /** Slot lanes [ego-L, ego-R, adj-L, adj-R] (null = none) of this frame. */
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
        /** 1 Euro filter (Casiez et al., CHI 2012): cutoff at rest, speed gain (px/s -> Hz) and cutoff of the speed estimate. */
        const val MIN_CUTOFF_HZ = 0.5
        const val BETA = 0.02
        const val D_CUTOFF_HZ = 1.0
        /** A new x at y_ref further than this from the filtered lane restarts the slot. */
        const val RESET_PX = 120.0
        /** A slot without a lane is dropped after this long (ms). */
        const val DROP_MS = 400L
        /** Fixed number of sampled levels per lane. */
        const val LEVELS = 8
        /** y_ref = cropTop + Y_REF_FRAC * cropH, as [LaneSmootherV3] / scripts/phone/score_g3_frame.py. */
        const val Y_REF_FRAC = 0.85
        /** The fit is a quadratic from this many points and px of y, else a line (LaneCleaner.QUAD_MIN_SPAN). */
        const val QUAD_MIN_SPAN = 40.0
        /** Mean |dx| (px) up to which a drawn lane counts as the same lane in [matchIndex]. */
        const val MATCH_PX = 70.0

        private const val YC = LaneCurve.YC
        private const val YS = LaneCurve.YS

        /** Least-squares curve through [pts] (image pixels; null with fewer than 2 points), y range = smallest / largest y of the points. */
        fun fitCurve(pts: List<Pair<Float, Float>>): LaneCurve? {
            if (pts.size < 2) return null
            val ys = pts.map { it.second.toDouble() }
            val minY = ys.min()
            val maxY = ys.max()
            val quad = pts.size >= 5 && (maxY - minY) >= QUAD_MIN_SPAN
            val k = if (quad) 3 else 2
            val m = Array(k) { DoubleArray(k + 1) }
            for ((xf, yf) in pts) {
                val x = xf.toDouble()
                val t = (yf.toDouble() - YC) / YS
                val f = doubleArrayOf(1.0, t, t * t)
                for (r in 0 until k) { for (s in 0 until k) m[r][s] += f[r] * f[s]; m[r][k] += f[r] * x }
            }
            val sol = solve(m, k)
            val c = if (sol == null) doubleArrayOf(pts.map { it.first.toDouble() }.average(), 0.0, 0.0)
            else doubleArrayOf(sol[0], sol[1], if (quad) sol[2] else 0.0)
            return LaneCurve(c[0], c[1], c[2], minY, maxY)
        }

        /** Gaussian elimination with partial pivoting on the augmented k x (k+1) matrix; null when singular (as LaneCleaner). */
        private fun solve(m: Array<DoubleArray>, k: Int): DoubleArray? {
            for (col in 0 until k) {
                var piv = col
                for (r in col + 1 until k) if (abs(m[r][col]) > abs(m[piv][col])) piv = r
                if (abs(m[piv][col]) < 1e-12) return null
                val tmp = m[col]; m[col] = m[piv]; m[piv] = tmp
                for (r in 0 until k) if (r != col) {
                    val f = m[r][col] / m[col][col]
                    for (s in col..k) m[r][s] -= f * m[col][s]
                }
            }
            return DoubleArray(k) { m[it][k] / m[it][it] }
        }

        /** x at [y] on the polyline (ys decreasing, xs the same length): linear between samples, the end value outside the range. */
        fun xAt(ys: DoubleArray, xs: DoubleArray, y: Double): Double {
            val n = ys.size
            if (y >= ys[0]) return xs[0]
            if (y <= ys[n - 1]) return xs[n - 1]
            for (k in 0 until n - 1) {
                if (y <= ys[k] && y >= ys[k + 1]) {
                    val dy = ys[k] - ys[k + 1]
                    return if (dy <= 0.0) xs[k] else xs[k] + (xs[k + 1] - xs[k]) * (ys[k] - y) / dy
                }
            }
            return xs[n - 1]
        }

        /**
         * Index in [drawn] of the lane that is [target] (a lane of the decision lanes) after smoothing: smallest mean |dx| over the
         * target's points inside the drawn lane's y range (>= 2 such points, <= [maxPx]); null when none. The ego marks of the HUD
         * index into the decision lanes, this finds the smoothed lane to draw them on.
         */
        fun matchIndex(target: List<Pair<Float, Float>>, drawn: List<List<Pair<Float, Float>>>, maxPx: Double = MATCH_PX): Int? {
            var best: Int? = null
            var bestD = Double.MAX_VALUE
            for ((j, d) in drawn.withIndex()) {
                if (d.size < 2) continue
                val dys = DoubleArray(d.size) { d[it].second.toDouble() }
                val dxs = DoubleArray(d.size) { d[it].first.toDouble() }
                // xAt needs decreasing y: the drawn lanes are near -> far
                if (dys.first() < dys.last()) { dys.reverse(); dxs.reverse() }
                var s = 0.0
                var n = 0
                for ((x, y) in target) {
                    if (y.toDouble() > dys[0] || y.toDouble() < dys[dys.size - 1]) continue
                    s += abs(x - xAt(dys, dxs, y.toDouble()))
                    n++
                }
                if (n >= 2 && s / n < bestD) { bestD = s / n; best = j }
            }
            return if (best != null && bestD <= maxPx) best else null
        }
    }
}
