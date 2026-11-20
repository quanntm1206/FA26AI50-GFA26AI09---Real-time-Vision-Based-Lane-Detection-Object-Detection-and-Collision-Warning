package com.fa26ai71.adas.proto

import kotlin.math.abs

data class LeadHoldResult(
    val lead: Track?,
    val reasons: List<String>,
) {
    val isHeld: Boolean get() = reasons.contains("LEAD_HELD")
}

/**
 * Sticky lead: keep last selected track_id briefly when the selector finds nothing.
 *
 * Port of Python `LeadHold` (hold_s 2.0, ADJACENT / lateral jump / range jump release).
 * On-device there is no lane relation / lateral metres → when [egoLane] is provided and
 * no metre lateral is supplied, release if bbox bottom-centre leaves the ego-lane
 * polygon widened by 0.5 lane width (reason LEAD_RELEASED_LATERAL_JUMP).
 */
class LeadHold(
    private val holdS: Double = 2.0,
    private val releaseRelations: Set<String> = setOf("ADJACENT"),
    private val maxLateralJumpM: Double = 1.5,
    private val maxRangeJumpFrac: Double = 0.3,
    private val laneWidenFrac: Float = 0.5f,
) {
    private var trackId: Int? = null
    private var lastSelectedTNs: Long? = null
    private var rangeM: Double? = null
    private var lateralM: Double? = null

    fun reset() {
        trackId = null
        lastSelectedTNs = null
        rangeM = null
        lateralM = null
    }

    fun update(
        selected: Track?,
        tracks: List<Track>,
        tNs: Long,
        egoLane: LaneBoundary? = null,
        relationOf: (Track) -> String? = { null },
        lateralMOf: (Track) -> Double? = { null },
        staleOf: (Track) -> Boolean = { false },
        /** amendment_7b (P1b): the widened ego-lane test of a held track uses the [LeadExt] lane extension; null = as before. */
        ext: LeadExt? = null,
    ): LeadHoldResult {
        if (selected != null) {
            rememberSelected(selected, tNs, lateralMOf)
            return LeadHoldResult(selected, listOf("LEAD_SELECTED"))
        }

        val tid = trackId
        val lastT = lastSelectedTNs
        if (tid == null || lastT == null) {
            return LeadHoldResult(null, emptyList())
        }

        val held = tracks.firstOrNull { it.id == tid }
        if (held == null) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_MISSING"))
        }

        if (staleOf(held)) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_STALE"))
        }

        val ageS = (tNs - lastT) / 1e9
        if (ageS > holdS) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_HOLD_EXPIRED"))
        }

        val relation = relationOf(held)
        if (relation != null && relation in releaseRelations) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_$relation"))
        }

        val curLat = lateralMOf(held)
        val rememberedLat = lateralM
        if (curLat != null && rememberedLat != null &&
            abs(curLat - rememberedLat) > maxLateralJumpM
        ) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_LATERAL_JUMP"))
        }

        // Image-space lateral when metres / relation are unavailable (phone path).
        if (curLat == null && rememberedLat == null && egoLane != null &&
            !insideWidenedEgoLane(held, egoLane, laneWidenFrac, ext)
        ) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_LATERAL_JUMP"))
        }

        val curRng = held.rangeM
        val rememberedRng = rangeM
        if (curRng != null && rememberedRng != null && abs(rememberedRng) > 0.0 &&
            abs(curRng - rememberedRng) / abs(rememberedRng) > maxRangeJumpFrac
        ) {
            reset()
            return LeadHoldResult(null, listOf("LEAD_RELEASED_RANGE_JUMP"))
        }

        updateRememberedGeometry(held, lateralMOf)
        return LeadHoldResult(held, listOf("LEAD_HELD"))
    }

    private fun rememberSelected(rec: Track, tNs: Long, lateralMOf: (Track) -> Double?) {
        trackId = rec.id
        lastSelectedTNs = tNs
        rangeM = rec.rangeM
        lateralM = lateralMOf(rec)
    }

    private fun updateRememberedGeometry(rec: Track, lateralMOf: (Track) -> Double?) {
        rec.rangeM?.let { rangeM = it }
        lateralMOf(rec)?.let { lateralM = it }
    }

    companion object {
        /** True if track bbox bottom-centre is inside ego lane widened by [widenFrac] * lane width. */
        fun insideWidenedEgoLane(
            track: Track,
            egoLane: LaneBoundary,
            widenFrac: Float = 0.5f,
            ext: LeadExt? = null,
        ): Boolean {
            if (egoLane.left.size < 2 || egoLane.right.size < 2) return false
            val y = track.box.bottomY
            val x = track.box.bottomCenterX
            val e = ext?.takeIf { it.applies(track) }
            val xl = (if (e != null) e.x(egoLane.left, y) else interpX(egoLane.left, y)) ?: return false
            val xr = (if (e != null) e.x(egoLane.right, y) else interpX(egoLane.right, y)) ?: return false
            val lo = minOf(xl, xr)
            val hi = maxOf(xl, xr)
            val laneW = hi - lo
            // Widen total width by widenFrac * laneW (half of that pad on each side).
            val pad = widenFrac * laneW * 0.5f
            return x in (lo - pad)..(hi + pad)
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
}
