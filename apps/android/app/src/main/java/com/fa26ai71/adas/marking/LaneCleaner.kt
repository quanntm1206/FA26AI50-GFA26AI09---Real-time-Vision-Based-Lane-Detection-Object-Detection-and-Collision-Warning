package com.fa26ai71.adas.marking

import kotlin.math.abs

/**
 * Post-decode cleaner of the row-anchor lane student (app_fps_protocol_v1 amendment 1d). On the A73 clip the per-row argmax of one
 * lane slot sometimes lands on the neighbouring marking / barrier for a few rows, which draws horizontal bars across two lanes (about
 * half of the frames, fp32 and QDQ alike: not a quantization effect). A lane (points bottom -> top, CULane 1640x590 pixels) is split
 * wherever two consecutive points step sideways more than [baseStepPx] + [slope] * |dy| (a real lane in perspective moves at most
 * ~5.3 px of x per px of y; adjacent row anchors are 4.5 px apart), and only the longest run with >= [minPoints] points is kept.
 * Mirrored in scripts/phone/lane_clean.py (same constants) for the PC replica, VAL F1 and the offline clip checks.
 */
object LaneCleaner {
    const val BASE_STEP_PX = 30.0
    const val SLOPE = 6.0
    const val MIN_POINTS = 2

    fun clean(
        lanes: List<List<Pair<Double, Double>>>,
        baseStepPx: Double = BASE_STEP_PX,
        slope: Double = SLOPE,
        minPoints: Int = MIN_POINTS,
    ): List<List<Pair<Double, Double>>> = lanes.mapNotNull { keepConsistent(it, baseStepPx, slope).takeIf { r -> r.size >= minPoints } }

    /**
     * Same rule on lanes in image pixels, where CULane x / y were scaled by [sx] / [sy] (crop width / 1640, crop height / 590):
     * |dx_img| <= BASE_STEP_PX * sx + SLOPE * (sx / sy) * |dy_img| is the CULane-scale limit.
     */
    fun cleanImage(lanes: List<List<Pair<Float, Float>>>, sx: Double, sy: Double): List<List<Pair<Float, Float>>> =
        clean(lanes.map { ln -> ln.map { (x, y) -> x.toDouble() to y.toDouble() } }, BASE_STEP_PX * sx, SLOPE * sx / sy)
            .map { ln -> ln.map { (x, y) -> x.toFloat() to y.toFloat() } }

    private fun ok(a: Pair<Double, Double>, b: Pair<Double, Double>, base: Double, slope: Double) =
        abs(b.first - a.first) <= base + slope * abs(b.second - a.second)

    /**
     * Splits [pts] into runs at sideways jumps, starts from the longest run and walks outwards (towards the bottom, then the top): a
     * later run is kept when its first point continues from the last kept point within the same limit, so a short excursion onto the
     * neighbouring line (the bar) is dropped while the lane beyond it is kept.
     */
    private fun keepConsistent(pts: List<Pair<Double, Double>>, base: Double, slope: Double): List<Pair<Double, Double>> {
        if (pts.size < 2) return pts
        val runs = ArrayList<IntRange>()
        var from = 0
        for (i in 1..pts.size) {
            if (i == pts.size || !ok(pts[i - 1], pts[i], base, slope)) { runs.add(from until i); from = i }
        }
        if (runs.size == 1) return pts
        val core = runs.indices.maxBy { runs[it].count() }
        val keep = BooleanArray(runs.size).also { it[core] = true }
        var edge = pts[runs[core].first]
        for (r in core - 1 downTo 0) if (ok(edge, pts[runs[r].last], base, slope)) { keep[r] = true; edge = pts[runs[r].first] }
        edge = pts[runs[core].last]
        for (r in core + 1 until runs.size) if (ok(edge, pts[runs[r].first], base, slope)) { keep[r] = true; edge = pts[runs[r].last] }
        return runs.indices.filter { keep[it] }.flatMap { r -> runs[r].map { pts[it] } }
    }
}
