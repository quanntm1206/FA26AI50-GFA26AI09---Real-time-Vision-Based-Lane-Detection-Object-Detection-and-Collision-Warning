package com.fa26ai71.adas.proto

/**
 * amendment 49: online camera calibration from the lane results the pipeline already has. Mirror of `calib` in E:/week_runs/a47_path.py:
 *  - cx / v0 = median x / y of the vanishing points of the lane results;
 *  - W_px = median of the ego-pair widths at the row v = lt + 0.85 * (cropBottom - lt) (lt = cropTop + rint(270 * cropH / 590)), over the
 *    widths inside the 10-90 % percentile band;
 *  - camH = [LANE_W_M] * (v - v0) / W_px.
 * [cx], [v0], [camH] are null until [MIN_FRAMES] lane results with an ego pair were seen. Thread safe (lane thread writes, main thread reads).
 * Pure Kotlin.
 */
class OnlineCalib(private val laneWidthM: Double = LANE_W_M) {
    private val vpX = ArrayList<Double>()
    private val vpY = ArrayList<Double>()
    private val widths = ArrayList<Double>()
    private var row = Double.NaN
    private var computedAt = -1
    private var cxV: Double? = null
    private var v0V: Double? = null
    private var hV: Double? = null
    private var wV: Double? = null

    /** The inputs and result of the height estimate at this moment (calib.csv), so it can be recomputed by hand. */
    data class Snapshot(val pairFrames: Int, val row: Double?, val v0: Double?, val widthPx: Double?, val laneWidthM: Double, val camH: Double?)

    @Synchronized fun snapshot(): Snapshot {
        refresh()
        return Snapshot(widths.size, row.takeIf { !it.isNaN() }, v0V, wV, laneWidthM, hV)
    }

    val cx: Double? @Synchronized get() = refresh().let { cxV }
    val v0: Double? @Synchronized get() = refresh().let { v0V }
    val camH: Double? @Synchronized get() = refresh().let { hV }

    /** Number of lane results with an ego pair so far. */
    val pairFrames: Int @Synchronized get() = widths.size

    @Synchronized fun reset() {
        vpX.clear(); vpY.clear(); widths.clear()
        row = Double.NaN; computedAt = -1; cxV = null; v0V = null; hV = null; wV = null
    }

    /**
     * One lane result: [lanes] (image pixels, as lanes.csv), the VP estimate of that frame ([vx], [vy], null = none), the frame size and the
     * lane crop top fraction of the pipeline.
     */
    @Synchronized fun observe(
        lanes: List<List<Pair<Float, Float>>>, vx: Float?, vy: Float?, w: Int, h: Int, cropTopFraction: Double,
    ) {
        if (vx != null && vy != null && vx.isFinite() && vy.isFinite()) { vpX.add(vx.toDouble()); vpY.add(vy.toDouble()) }
        val ch = minOf(h, (w / CULANE_ASPECT).toInt())
        val top = (cropTopFraction * h).toInt().coerceIn(0, maxOf(h - ch, 0))
        val lt = top + Math.rint(270.0 * ch / 590.0)
        val v = lt + 0.85 * (top + ch - lt)
        row = v
        var xl: Double? = null
        var xr: Double? = null
        for (ln in lanes) {
            if (ln.size < 2) continue
            val x = xAt(ln, v) ?: continue
            if (x < w / 2.0) { if (xl == null || x > xl) xl = x } else if (xr == null || x < xr) xr = x
        }
        if (xl != null && xr != null) widths.add(Math.abs(xr - xl))
    }

    private fun refresh() {
        val n = widths.size
        if (n < MIN_FRAMES) return
        if (computedAt >= 0 && n - computedAt < REFRESH_EVERY) return
        computedAt = n
        val sorted = widths.sorted()
        val lo = percentile(sorted, 10.0)
        val hi = percentile(sorted, 90.0)
        val band = sorted.filter { it >= lo && it <= hi }
        if (band.isEmpty() || vpX.isEmpty()) { cxV = null; v0V = null; hV = null; wV = null; return }
        val wPx = median(band)
        val v0m = median(vpY.sorted())
        cxV = median(vpX.sorted())
        v0V = v0m
        wV = wPx
        hV = if (wPx > 0.0 && row > v0m) laneWidthM * (row - v0m) / wPx else null
    }

    companion object {
        const val LANE_W_M = 3.5
        const val MIN_FRAMES = 200
        /** The medians are recomputed after this many new ego-pair frames (the first time at [MIN_FRAMES]). */
        const val REFRESH_EVERY = 10
        private const val CULANE_ASPECT = 1640.0 / 590.0

        /** x of the polyline [pts] at row [y] by linear interpolation; null outside its y range (score_g3_frame.x_at). */
        internal fun xAt(pts: List<Pair<Float, Float>>, y: Double): Double? {
            val p = pts.sortedBy { it.second }
            if (y < p.first().second || y > p.last().second) return null
            for (i in 0 until p.size - 1) {
                val y0 = p[i].second.toDouble(); val y1 = p[i + 1].second.toDouble()
                if (y <= y1) {
                    if (y1 == y0) return p[i + 1].first.toDouble()
                    return p[i].first + (y - y0) / (y1 - y0) * (p[i + 1].first - p[i].first)
                }
            }
            return p.last().first.toDouble()
        }

        internal fun median(sorted: List<Double>): Double {
            val n = sorted.size
            return if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        }

        /** numpy.percentile (linear interpolation) of an ascending list. */
        internal fun percentile(sorted: List<Double>, q: Double): Double {
            val pos = q / 100.0 * (sorted.size - 1)
            val lo = Math.floor(pos).toInt()
            val hi = minOf(lo + 1, sorted.size - 1)
            return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo])
        }
    }
}
