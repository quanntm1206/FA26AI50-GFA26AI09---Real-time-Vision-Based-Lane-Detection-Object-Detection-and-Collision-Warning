package com.fa26ai71.adas.proto

data class LaneBoundary(
    val left: List<Pair<Float, Float>>,
    val right: List<Pair<Float, Float>>,
)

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
    ): Track? {
        val yHorizon = yHorizonFrac * frameH
        val candidates = tracks.filter { it.box.className in VEHICLE && it.rangeM != null }
        if (candidates.isEmpty()) return null

        fun inEgoPolygon(t: Track): Boolean {
            val lane = egoLane ?: return false
            if (lane.left.size < 2 || lane.right.size < 2) return false
            val y = t.box.bottomY
            val x = t.box.bottomCenterX
            val xl = interpX(lane.left, y) ?: return false
            val xr = interpX(lane.right, y) ?: return false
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
        val pool = if (inLane.isNotEmpty()) inLane else candidates.filter { inCorridor(it) }
        return pool.minByOrNull { it.rangeM!! }
    }

    fun egoLaneFromUfld(
        lanes: List<List<Pair<Float, Float>>>,
        frameW: Int,
        frameH: Int,
    ): LaneBoundary? {
        if (lanes.isEmpty()) return null
        val bottomY = frameH * 0.9f
        data class Cand(val x: Float, val pts: List<Pair<Float, Float>>)
        val cands = ArrayList<Cand>()
        for (ln in lanes) {
            if (ln.size < 2) continue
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

    private fun interpX(pts: List<Pair<Float, Float>>, y: Float): Float? {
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
