package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.max

/**
 * Row-continuity filter of the decoded row-anchor lanes (app_fps_protocol_v1 amendment 4b, candidate C1, extra `lane_rowfilter=on`).
 *
 * UFLDv2 picks one x per row anchor, so on the far rows the pick sometimes jumps onto a neighbouring marking and the lane shows a
 * horizontal zig-zag bar (row-anchor quantisation, Qin et al., TPAMI, doi:10.1109/TPAMI.2022.3182097). Rule, per lane, walking the
 * points in the order given (the decoder outputs them from the bottom row up) and comparing each point with the previous KEPT point:
 *  - the first point is kept;
 *  - a point is dropped when |dx| > max([MIN_CELLS] * cellPx, [SLOPE] * dy), dy = |y - y of the previous kept point| (all in the
 *    pixels of the lane coordinates), so a point exactly at the limit is kept;
 *  - after [MAX_DROPS] consecutive drops the lane stops there: that point and every point after it are discarded; a kept point resets
 *    the count.
 * Lanes keep their order; a lane without points is dropped. A lane with a single point is passed on (LaneCleaner drops it).
 *
 * `cellPx` = width of one grid cell in the lane coordinates = image width / grid (grid from the decoder, [DEFAULT_GRID] = 100).
 * Applied to the lanes of the lane runtime (bitmap pixels) before [LaneCleaner], in every lane_smooth mode; with the extra off the
 * filter is not called and the lane path is unchanged. Mirrored in scripts/phone/lane_mirror.py (lane_row_filter).
 */
object LaneRowFilter {
    /** Minimum allowed step: this many grid cells. */
    const val MIN_CELLS = 2.0
    /** Allowed step per pixel of dy (about 8.5 degrees from vertical). */
    const val SLOPE = 0.15
    /** Consecutive drops after which the lane ends. */
    const val MAX_DROPS = 3
    /** Grid of the lane student's decoder (UfldV2Decoder default). */
    const val DEFAULT_GRID = 100

    fun filter(lanes: List<List<Pair<Float, Float>>>, cellPx: Float): List<List<Pair<Float, Float>>> {
        require(cellPx > 0f) { "cellPx $cellPx" }
        val minDx = MIN_CELLS * cellPx
        return lanes.mapNotNull { filterLane(it, minDx) }
    }

    private fun filterLane(pts: List<Pair<Float, Float>>, minDx: Double): List<Pair<Float, Float>>? {
        val kept = ArrayList<Pair<Float, Float>>(pts.size)
        var drops = 0
        for (p in pts) {
            if (kept.isEmpty()) { kept.add(p); continue }
            val prev = kept[kept.size - 1]
            val limit = max(minDx, SLOPE * abs((p.second - prev.second).toDouble()))
            if (abs((p.first - prev.first).toDouble()) > limit) {
                drops++
                if (drops >= MAX_DROPS) break
                continue
            }
            drops = 0
            kept.add(p)
        }
        return kept.ifEmpty { null }
    }
}
