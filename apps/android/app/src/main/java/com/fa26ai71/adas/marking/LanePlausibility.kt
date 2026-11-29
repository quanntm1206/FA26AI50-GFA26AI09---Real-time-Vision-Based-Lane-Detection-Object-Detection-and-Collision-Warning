package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Lane plausibility filter (app_fps_protocol_v1 amendment 6, candidate VP, extra `lane_vp=on`): drops decoded lanes that cannot be
 * lane boundaries of the ego road, using the vanishing point (VP) and the virtual lane of the same frame. Lane boundaries of a
 * flat road converge to the VP (Lee et al., VPGNet, ICCV 2017, doi:10.1109/ICCV.2017.215) and their spacing follows the flat-road
 * geometry (Stein, Mano, Shashua, IEEE IV 2003, doi:10.1109/IVS.2003.1212895). Rules, in this order, on the lanes of one result
 * (points (x, y), bitmap pixels, as the decoder outputs them):
 *  1. vp: the line of the lower 40 % of the lane ([VanishingPoint.lowerLine]) passes more than [tolVpPx] from vp.x at y = vp.y: the
 *     lane is dropped. A lane without such a line (fewer than 3 points there) is not judged and stays.
 *  2. jitter: the RMS residual of the least-squares quadratic x(y) through all points of the lane is above [tolJPx]: dropped. A lane
 *     with fewer than [MIN_J_POINTS] points (or a degenerate y range) is not judged.
 *  3. width: the ego pair = per side the nearest lane to the image centre at y_ref = [Y_REF_FRAC] * H (x of the lower-40 % line there,
 *     extrapolated when the lane stops above y_ref; lanes without such a line are not candidates), taken from the lanes left after
 *     rules 1 and 2. When both exist and the ego width at y_ref is outside [[minWidthRatio], [maxWidthRatio]] times
 *     virtual.widthAt(y_ref), both lanes are dropped. (The virtual lane is the width of the ego CAR, so a real 3.5 m lane sits near
 *     1.9 times it.)
 *  4. lead truncation: with a lead box, every lane that has points with y < box.y2 and x inside [box.x1, box.x2] is cut there: the
 *     point with the largest such y and every point at or above it are removed (the lane is not drawn past the lead vehicle); a
 *     lane left without points is dropped.
 * Kept lanes keep their order and points. [apply] returns the lanes and a map of how many lanes each rule dropped / cut
 * ([REASONS], every key present). Constructor defaults are the initial values of the protocol; they are tuned offline on
 * minutes 0-5 of the clip (lane_replay.py --vp-params) and the tuned values are passed in. Mirrored in scripts/phone/lane_mirror.py
 * (LanePlausibilityMirror).
 */
class LanePlausibility(
    val tolVpPx: Float = TOL_VP_PX,
    val minWidthRatio: Float = MIN_WIDTH_RATIO,
    val maxWidthRatio: Float = MAX_WIDTH_RATIO,
    val tolJPx: Float = TOL_J_PX,
) {
    init {
        require(tolVpPx > 0f) { "tolVpPx $tolVpPx" }
        require(tolJPx > 0f) { "tolJPx $tolJPx" }
        require(minWidthRatio > 0f && minWidthRatio < maxWidthRatio) { "width ratios $minWidthRatio .. $maxWidthRatio" }
    }

    /** Lanes after the filter and the per-rule counts (keys [REASONS]). */
    data class Result(val lanes: List<List<Pair<Float, Float>>>, val reasons: Map<String, Int>)

    fun apply(
        lanes: List<List<Pair<Float, Float>>>,
        vp: VpPoint,
        virtual: VirtualLane,
        leadBox: OcclusionBox?,
    ): Result {
        val counts = LinkedHashMap<String, Int>().also { m -> REASONS.forEach { m[it] = 0 } }
        // 1. + 2.: distance of the lane line to the VP, then jitter
        val kept = ArrayList<List<Pair<Float, Float>>>(lanes.size)
        for (ln in lanes) {
            val line = VanishingPoint.lowerLine(ln)
            if (line != null && abs(line.xAt(vp.y.toDouble()) - vp.x) > tolVpPx) {
                counts[REASON_VP] = counts.getValue(REASON_VP) + 1
                continue
            }
            val rms = quadraticRms(ln)
            if (rms != null && rms > tolJPx) {
                counts[REASON_JITTER] = counts.getValue(REASON_JITTER) + 1
                continue
            }
            kept.add(ln)
        }
        // 3. ego pair width against the virtual lane
        val yRef = Y_REF_FRAC * virtual.imageH
        val (il, ir) = egoIndices(kept, virtual.imageW.toFloat(), yRef)
        var lanesOut: List<List<Pair<Float, Float>>> = kept
        if (il >= 0 && ir >= 0) {
            val width = VanishingPoint.lowerLine(kept[ir])!!.xAt(yRef) - VanishingPoint.lowerLine(kept[il])!!.xAt(yRef)
            val vw = virtual.widthAt(yRef.toFloat()).toDouble()   // Float rounding of the row: far below a pixel of width
            if (vw > 0.0 && (width < minWidthRatio * vw || width > maxWidthRatio * vw)) {
                lanesOut = kept.filterIndexed { i, _ -> i != il && i != ir }
                counts[REASON_WIDTH] = counts.getValue(REASON_WIDTH) + 2
            }
        }
        // 4. truncate at the lead box
        if (leadBox != null) {
            val cut = ArrayList<List<Pair<Float, Float>>>(lanesOut.size)
            for (ln in lanesOut) {
                var cutY = Double.NEGATIVE_INFINITY
                for ((x, y) in ln) {
                    if (y < leadBox.y2 && x >= leadBox.x1 && x <= leadBox.x2 && y > cutY) cutY = y.toDouble()
                }
                if (cutY == Double.NEGATIVE_INFINITY) {
                    cut.add(ln)
                    continue
                }
                counts[REASON_LEAD_TRUNCATED] = counts.getValue(REASON_LEAD_TRUNCATED) + 1
                val t = ln.filter { it.second > cutY }
                if (t.isEmpty()) counts[REASON_LEAD_EMPTY] = counts.getValue(REASON_LEAD_EMPTY) + 1 else cut.add(t)
            }
            lanesOut = cut
        }
        return Result(lanesOut, counts)
    }

    companion object {
        /** Initial values of the protocol (amendment 6); constructor parameters of [LanePlausibility]. */
        const val TOL_VP_PX = 60f
        const val MIN_WIDTH_RATIO = 0.9f
        const val MAX_WIDTH_RATIO = 2.6f
        const val TOL_J_PX = 6f
        /** Row of the ego pair, as a fraction of the image height H (extrapolated along the lane line when the lane does not reach it). */
        const val Y_REF_FRAC = 0.85
        /** Fewest points of the quadratic fit that is judged. */
        const val MIN_J_POINTS = 4
        /** y scale of the quadratic fit: t = (y - mean y) / [J_Y_SCALE]. */
        private const val J_Y_SCALE = 100.0

        const val REASON_VP = "vp"
        const val REASON_JITTER = "jitter"
        const val REASON_WIDTH = "width"
        const val REASON_LEAD_TRUNCATED = "lead_truncated"
        const val REASON_LEAD_EMPTY = "lead_empty"
        val REASONS: List<String> = listOf(REASON_VP, REASON_JITTER, REASON_WIDTH, REASON_LEAD_TRUNCATED, REASON_LEAD_EMPTY)

        /**
         * Indices in [lanes] of the ego pair at row [yRef]: per side the lane whose lower-40 % line has x at [yRef] nearest to the image
         * centre ([imageW] / 2): left = largest x < centre, right = smallest x >= centre (the first of equal x wins); -1 = none.
         */
        fun egoIndices(lanes: List<List<Pair<Float, Float>>>, imageW: Float, yRef: Double): Pair<Int, Int> {
            val cx = imageW / 2.0
            var il = -1
            var ir = -1
            var xl = 0.0
            var xr = 0.0
            for (i in lanes.indices) {
                val x = VanishingPoint.lowerLine(lanes[i])?.xAt(yRef) ?: continue
                if (!x.isFinite()) continue
                if (x < cx) {
                    if (il < 0 || x > xl) { il = i; xl = x }
                } else if (ir < 0 || x < xr) {
                    ir = i; xr = x
                }
            }
            return il to ir
        }

        /** The ego pair (left, right) of [lanes] at row [yRef], null per missing side; see [egoIndices]. */
        fun egoPair(
            lanes: List<List<Pair<Float, Float>>>,
            imageW: Float,
            yRef: Double,
        ): Pair<List<Pair<Float, Float>>?, List<Pair<Float, Float>>?> {
            val (il, ir) = egoIndices(lanes, imageW, yRef)
            return lanes.getOrNull(il) to lanes.getOrNull(ir)
        }

        /**
         * RMS of the residuals of the least-squares quadratic x = c0 + c1 t + c2 t^2, t = (y - mean y) / 100, through all points; null with
         * fewer than [MIN_J_POINTS] points or a singular fit (all points on one row).
         */
        fun quadraticRms(pts: List<Pair<Float, Float>>): Double? {
            val n = pts.size
            if (n < MIN_J_POINTS) return null
            val ym = pts.sumOf { it.second.toDouble() } / n
            val m = Array(3) { DoubleArray(4) }
            for ((px, py) in pts) {
                val t = (py.toDouble() - ym) / J_Y_SCALE
                val f = doubleArrayOf(1.0, t, t * t)
                for (r in 0 until 3) {
                    for (s in 0 until 3) m[r][s] += f[r] * f[s]
                    m[r][3] += f[r] * px.toDouble()
                }
            }
            val c = solve3(m) ?: return null
            var ss = 0.0
            for ((px, py) in pts) {
                val t = (py.toDouble() - ym) / J_Y_SCALE
                val e = px.toDouble() - (c[0] + c[1] * t + c[2] * t * t)
                ss += e * e
            }
            return sqrt(ss / n)
        }

        /** Gauss-Jordan elimination with partial pivoting on the augmented 3 x 4 matrix (LaneCleaner.solve); null when singular. */
        private fun solve3(m: Array<DoubleArray>): DoubleArray? {
            val k = 3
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
    }
}
