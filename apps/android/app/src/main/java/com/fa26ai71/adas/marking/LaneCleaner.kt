package com.fa26ai71.adas.marking

import kotlin.math.abs

/**
 * Post-decode cleaner of the row-anchor lane student (app_fps_protocol_v1 amendment 1d, v2). The student picks x per row anchor, so on
 * the A73 clip its lanes are jagged and the top of one lane often bends onto the neighbouring marking / barrier (a "bar" across two
 * lanes; fp32 and QDQ alike), while CLRNet draws smooth lines. Lanes in the image are straight lines or gentle curves, so each lane
 * (points (x, y), CULane 1640x590 pixels) is replaced by a robust smooth fit:
 *  1. RANSAC line x = a + b*y over every point pair at least [MIN_PAIR_DY] apart (deterministic: all pairs, first best kept):
 *     most points within [LINE_TOL_PX];
 *  2. least-squares quadratic x(y) on those inliers (a line when they span < [QUAD_MIN_SPAN] px of y or are < 5);
 *  3. points within [FIT_TOL_PX] of that curve, refit once, and output (curve(y), y) at those points' rows.
 * Lanes with < [MIN_POINTS] points are dropped. Mirrored in scripts/phone/lane_clean.py (same constants and order).
 * Amendment 4 (L1): [curves] / [cleanImageCurves] expose the final quadratic of each kept lane as a [LaneCurve]; [clean] and
 * [cleanImage] are unchanged.
 */
object LaneCleaner {
    const val LINE_TOL_PX = 12.0
    const val FIT_TOL_PX = 14.0
    /** v3: tolerance grows linearly with distance, x(1 + FAR_GAIN) at the crop top (y 270) vs the bottom (y 590): far points are noisier. */
    const val FAR_GAIN = 0.5
    const val MIN_PAIR_DY = 10.0
    const val QUAD_MIN_SPAN = 40.0
    const val MIN_POINTS = 2

    fun clean(lanes: List<List<Pair<Double, Double>>>, scaleX: Double = 1.0): List<List<Pair<Double, Double>>> =
        lanes.mapNotNull { fitLane(it, scaleX).takeIf { r -> r.size >= MIN_POINTS } }

    /**
     * Same on lanes in image pixels, where CULane x / y were scaled by [sx] / [sy] (crop width / 1640, crop height / 590): converted
     * back to the CULane scale, cleaned, converted again.
     */
    fun cleanImage(lanes: List<List<Pair<Float, Float>>>, sx: Double, sy: Double, x0: Double = 0.0, y0: Double = 0.0): List<List<Pair<Float, Float>>> =
        clean(lanes.map { ln -> ln.map { (x, y) -> (x - x0) / sx to (y - y0) / sy } })
            .map { ln -> ln.map { (x, y) -> (x * sx + x0).toFloat() to (y * sy + y0).toFloat() } }

    /**
     * Amendment 4 (L1): the final fitted curve of every lane [clean] keeps, same lanes in the same order, in the scale of [lanes]
     * (CULane pixels). yMin / yMax = the smallest / largest y of the points [clean] outputs for that lane. A lane passed through
     * unfitted (< 3 points, or no pair of points [MIN_PAIR_DY] apart) gets the least-squares line / quadratic of its own points.
     */
    fun curves(lanes: List<List<Pair<Double, Double>>>, scaleX: Double = 1.0): List<LaneCurve> =
        lanes.mapNotNull { curveOf(fitLaneFull(it, scaleX)) }

    /**
     * [curves] for lanes in image pixels (CULane x / y scaled by [sx] / [sy], offset [x0] / [y0]), as [cleanImage]: the curves are
     * in image pixels ([LaneCurve.toImage]). Sampling one of them every 10 px gives (up to Float rounding) the points of [cleanImage]
     * on the same rows plus the grid in between.
     */
    fun cleanImageCurves(lanes: List<List<Pair<Float, Float>>>, sx: Double, sy: Double, x0: Double = 0.0, y0: Double = 0.0): List<LaneCurve> =
        curves(lanes.map { ln -> ln.map { (x, y) -> (x - x0) / sx to (y - y0) / sy } }).map { it.toImage(sx, sy, x0, y0) }

    /** Result of fitting one lane: its final curve (null when none) and the points [clean] outputs for it. */
    private class Fit(val curve: DoubleArray?, val points: List<Pair<Double, Double>>)

    private fun curveOf(f: Fit): LaneCurve? {
        val c = f.curve ?: return null
        if (f.points.size < MIN_POINTS) return null
        return LaneCurve(c[0], c[1], c[2], f.points.minOf { it.second }, f.points.maxOf { it.second })
    }

    private fun fitLane(pts: List<Pair<Double, Double>>, scaleX: Double): List<Pair<Double, Double>> = fitLaneFull(pts, scaleX).points

    private fun fitLaneFull(pts: List<Pair<Double, Double>>, scaleX: Double): Fit {
        if (pts.size < 3) return Fit(if (pts.size >= 2) fit(pts) else null, pts)
        // 1. RANSAC line over all pairs
        var bestA = 0.0; var bestB = 0.0; var bestN = -1
        for (i in pts.indices) for (j in i + 1 until pts.size) {
            val dy = pts[j].second - pts[i].second
            if (abs(dy) < MIN_PAIR_DY) continue
            val b = (pts[j].first - pts[i].first) / dy
            val a = pts[i].first - b * pts[i].second
            var n = 0
            for (p in pts) if (abs(p.first - (a + b * p.second)) <= tol(p.second, LINE_TOL_PX) * scaleX) n++
            if (n > bestN) { bestN = n; bestA = a; bestB = b }
        }
        if (bestN < 0) return Fit(fit(pts), pts)
        var inl = pts.filter { abs(it.first - (bestA + bestB * it.second)) <= tol(it.second, LINE_TOL_PX) * scaleX }
        // 2.-3. quadratic (or line) on the inliers, re-select within FIT_TOL_PX, refit once
        var c = fit(inl)
        inl = pts.filter { abs(it.first - curveX(c, it.second)) <= tol(it.second, FIT_TOL_PX) * scaleX }
        if (inl.size < MIN_POINTS) return Fit(null, emptyList())
        c = fit(inl)
        return Fit(c, inl.map { curveX(c, it.second) to it.second })
    }

    /** Tolerance at CULane row y: [base] at the bottom (590), base * (1 + FAR_GAIN) at the crop top (270). */
    fun tol(y: Double, base: Double): Double = base * (1.0 + FAR_GAIN * ((590.0 - y) / 320.0).coerceIn(0.0, 1.0))

    private const val YC = LaneCurve.YC      // centre / scale of y for a well-conditioned quadratic (430 / 100)
    private const val YS = LaneCurve.YS

    private fun curveX(c: DoubleArray, y: Double): Double { val t = (y - YC) / YS; return c[0] + c[1] * t + c[2] * t * t }

    /** Least squares x = c0 + c1 t + c2 t^2, t = (y - YC) / YS; c2 = 0 when the y span is short or there are < 5 points. */
    private fun fit(p: List<Pair<Double, Double>>): DoubleArray {
        val ys = p.map { it.second }
        val quad = p.size >= 5 && (ys.max() - ys.min()) >= QUAD_MIN_SPAN
        val k = if (quad) 3 else 2
        val m = Array(k) { DoubleArray(k + 1) }
        for ((x, y) in p) {
            val t = (y - YC) / YS
            val f = doubleArrayOf(1.0, t, t * t)
            for (r in 0 until k) { for (s in 0 until k) m[r][s] += f[r] * f[s]; m[r][k] += f[r] * x }
        }
        val sol = solve(m, k) ?: return doubleArrayOf(p.map { it.first }.average(), 0.0, 0.0)
        return doubleArrayOf(sol[0], sol[1], if (quad) sol[2] else 0.0)
    }

    /** Gaussian elimination with partial pivoting on the augmented k x (k+1) matrix; null when singular. */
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
}
