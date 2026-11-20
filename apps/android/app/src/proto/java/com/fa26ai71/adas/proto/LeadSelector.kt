package com.fa26ai71.adas.proto

data class LaneBoundary(
    val left: List<Pair<Float, Float>>,
    val right: List<Pair<Float, Float>>,
)

/**
 * Ego corridor on a flat road from the camera intrinsics (RunConfig lead=geo): lateral offset of the box bottom centre
 * X = (u - cx) * camH / (y - horizonY) (f_x ~ f_y), in the corridor when |X| <= halfWidthM (1.75 m = half a 3.5 m lane,
 * the corridor of ADAS_Pipeline_v1 / app_test_protocol_v1). Null lateral above the horizon (no ground contact point).
 */
data class GeoCorridor(val cx: Float, val horizonY: Float, val camH: Float, val halfWidthM: Float = 1.75f) {
    fun lateralM(t: Track): Float? {
        val dy = t.box.bottomY - horizonY
        if (dy <= 1f) return null
        return (t.box.bottomCenterX - cx) * camH / dy
    }

    fun contains(t: Track): Boolean = lateralM(t)?.let { kotlin.math.abs(it) <= halfWidthM } ?: false
}

/**
 * amendment_7 (P1) lane extension of the ego-lane polygon: for a candidate with range <= [maxRangeM] whose box bottom row is above the top
 * point of a lane boundary, the boundary continues on the straight line from that top point to the vanishing point ([vpX], [vpY]) instead of
 * the vertical extension of [LeadSelector.interpX]; a bottom row at or above vpY is outside. Mirrored in scripts/phone/lead_ext_replay.py.
 */
data class LeadExt(val vpX: Float, val vpY: Float, val maxRangeM: Double = 40.0) {
    fun applies(t: Track): Boolean = t.rangeM?.let { it <= maxRangeM } == true

    /** x of the boundary [pts] at row [y]; null = no boundary there (above the VP row). */
    fun x(pts: List<Pair<Float, Float>>, y: Float): Float? {
        val top = pts.minByOrNull { it.second } ?: return null
        if (y >= top.second) return LeadSelector.interpX(pts, y)
        if (y <= vpY || top.second <= vpY) return null
        return top.first + (vpX - top.first) * (top.second - y) / (top.second - vpY)
    }

    companion object {
        /** amendment_7b (P1b): lanes with fewer points are not ego boundaries. */
        const val P1B_MIN_LANE_POINTS = 5
        const val MODE_OFF = "off"
        const val MODE_P1 = "p1"
        const val MODE_P1B = "p1b"
    }
}

object LeadSelector {
    private val VEHICLE = setOf(
        "car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian",
    )

    fun select(
        tracks: List<Track>,
        egoLane: LaneBoundary?,
        frameW: Int,
        frameH: Int,
        yHorizonFrac: Float = 0.45f,
        corridorHalfFrac: Float = 0.12f,
        /** When set, replaces the frame-fraction corridor used without an ego lane (lead=geo). */
        geo: GeoCorridor? = null,
        /** amendment_7 (lead_ext p1 / p1b): lane extension toward the VP for near candidates; null = as before. */
        ext: LeadExt? = null,
    ): Track? {
        val yHorizon = yHorizonFrac * frameH
        val candidates = tracks.filter { it.box.className in VEHICLE && it.rangeM != null }
        if (candidates.isEmpty()) return null

        fun inEgoPolygon(t: Track): Boolean {
            val lane = egoLane ?: return false
            if (lane.left.size < 2 || lane.right.size < 2) return false
            val y = t.box.bottomY
            val x = t.box.bottomCenterX
            val e = ext?.takeIf { it.applies(t) }
            val xl = (if (e != null) e.x(lane.left, y) else interpX(lane.left, y)) ?: return false
            val xr = (if (e != null) e.x(lane.right, y) else interpX(lane.right, y)) ?: return false
            val lo = minOf(xl, xr)
            val hi = maxOf(xl, xr)
            return x in lo..hi
        }

        fun inCorridor(t: Track): Boolean {
            val y = t.box.bottomY
            val denom = (frameH - yHorizon).coerceAtLeast(1f)
            val half = corridorHalfFrac * frameW * ((y - yHorizon) / denom).coerceAtLeast(0f)
            return kotlin.math.abs(t.box.bottomCenterX - frameW / 2f) < half
        }

        val inLane = candidates.filter { inEgoPolygon(it) }
        val pool = if (inLane.isNotEmpty()) inLane else candidates.filter { if (geo != null) geo.contains(it) else inCorridor(it) }
        return pool.minByOrNull { it.rangeM!! }
    }

    fun egoLaneFromUfld(
        lanes: List<List<Pair<Float, Float>>>,
        frameW: Int,
        frameH: Int,
        /** amendment_7b (P1b): lanes with fewer points are ignored; 2 = as before. */
        minPoints: Int = 2,
    ): LaneBoundary? {
        if (lanes.isEmpty()) return null
        val bottomY = frameH * 0.9f
        data class Cand(val x: Float, val pts: List<Pair<Float, Float>>)
        val cands = ArrayList<Cand>()
        for (ln in lanes) {
            if (ln.size < maxOf(2, minPoints)) continue
            val x = interpX(ln, bottomY) ?: ln.maxByOrNull { it.second }?.first ?: continue
            cands += Cand(x, ln)
        }
        if (cands.size < 2) return null
        val cx = frameW / 2f
        val left = cands.filter { it.x <= cx }.maxByOrNull { it.x }
        val right = cands.filter { it.x >= cx }.minByOrNull { it.x }
        if (left == null || right == null) return null
        return LaneBoundary(left.pts, right.pts)
    }

    internal fun interpX(pts: List<Pair<Float, Float>>, y: Float): Float? {
        if (pts.isEmpty()) return null
        val sorted = pts.sortedBy { it.second }
        if (y <= sorted.first().second) return sorted.first().first
        if (y >= sorted.last().second) return sorted.last().first
        for (i in 0 until sorted.size - 1) {
            val (x0, y0) = sorted[i]
            val (x1, y1) = sorted[i + 1]
            if (y0 <= y && y <= y1 && y1 > y0) {
                val t = (y - y0) / (y1 - y0)
                return x0 + t * (x1 - x0)
            }
        }
        return null
    }
}
