package com.fa26ai71.adas.proto

/**
 * One track of a frame as [CutInDetector] sees it: box bottom-centre (image px), the range and the TTC the app logs for that track
 * (tracks.csv range_m / ttc_s; null = none). [sampled] false = no detector measurement on this frame (SimpleTracker prediction or a
 * skipped detector frame): the track still counts as present but gives no sample and no candidate decision.
 */
data class CutInTrack(
    val id: Int,
    val bottomCenterX: Float,
    val bottomY: Float,
    val rangeM: Double?,
    val ttcS: Double?,
    val sampled: Boolean = true,
)

/** A cut-in warning that started on one frame: time [tS], time-to-line-crossing [tlcS] and the track's range (null = none). */
data class CutInEvent(val trackId: Int, val tS: Double, val tlcS: Double, val rangeM: Double?)

/** Result of one [CutInDetector.update]: [ids] = tracks with an active cut-in warning, [started] = warnings that began on this frame. */
data class CutInFrame(val ids: List<Int>, val started: List<CutInEvent>) {
    companion object {
        val EMPTY = CutInFrame(emptyList(), emptyList())
    }
}

/**
 * Cut-in warning (app_fps_protocol_v1 amendment 5, item CI; extra `cutin=on`, default off).
 *
 * Per track that is not the lead, with the ego lane of lead selection ([LeadSelector.egoLaneFromUfld] on the same lanes) taken at the
 * y of the box bottom:
 *  - lateral gap d (m): distance in px from the box bottom-centre to the nearer ego boundary, > 0 outside the lane (left of the left
 *    boundary or right of the right boundary), <= 0 inside; px -> m with the lane width at that y = [LANE_WIDTH_M] (3.5 m);
 *  - lateral speed v = least-squares slope of d over the last [HISTORY_S] s (>= [MIN_SAMPLES] samples, detector frames only);
 *  - time to line crossing TLC = d / -v when v < 0 (closing), else none;
 *  - candidate frame: 0 < d <= [ADJACENT_MAX_M] (adjacent lane), TLC <= [TLC_MAX_S] and (range <= [RANGE_MAX_M] or track ttc <= [TTC_MAX_S]);
 *  - warning after [CONFIRM_FRAMES] consecutive candidate frames, one event per track per crossing, kept until d <= 0 for
 *    [RELEASE_HOLD_S] s (d <= 0 plus 1 s) or the track is gone (not in the frame's track list).
 * The lead is never a new candidate; a warning that is already active keeps running when its track becomes the lead.
 *
 * No ego lane (null) -> no cut-in: the frame outputs nothing, the sample histories and confirm counters are cleared, and an already
 * active warning stays armed (no second event for the same crossing) but is not output until the ego lane is back.
 * A track without a box bottom on the lane (no lane x at that y) is treated like a frame without a sample.
 *
 * Constants are the registered values; this is an engineering rule, there is no literature source behind them.
 * Mirrored in scripts/phone/cutin_replay.py (same rules on tracks.csv + lanes.csv).
 */
class CutInDetector {
    private class State {
        val ts = ArrayList<Double>()
        val ds = ArrayList<Double>()
        var confirm = 0
        var active = false
        var insideSinceS: Double? = null

        fun clearSamples() {
            ts.clear()
            ds.clear()
            confirm = 0
            insideSinceS = null
        }
    }

    private val states = HashMap<Int, State>()

    fun reset() = states.clear()

    /** One frame at time [tS] (s, monotonic): [ego] = ego lane (null = none), [tracks] = the tracks of the frame, [leadId] = the lead's track id. */
    fun update(tS: Double, ego: LaneBoundary?, tracks: List<CutInTrack>, leadId: Int?): CutInFrame {
        states.keys.retainAll(tracks.mapTo(HashSet()) { it.id })
        if (ego == null) {
            for (s in states.values) s.clearSamples()
            return CutInFrame.EMPTY
        }
        val ids = ArrayList<Int>()
        val started = ArrayList<CutInEvent>()
        for (tr in tracks) {
            val known = states[tr.id]
            if (!tr.sampled) {
                if (known?.active == true) ids += tr.id
                continue
            }
            val d = lateralGapM(ego, tr.bottomCenterX, tr.bottomY)
            if (d == null) {
                if (known != null) {
                    known.clearSamples()
                    if (known.active) ids += tr.id
                }
                continue
            }
            if (known == null && tr.id == leadId) continue
            val s = known ?: State().also { states[tr.id] = it }
            if (s.ts.isNotEmpty() && tS <= s.ts.last()) s.clearSamples()
            s.ts += tS
            s.ds += d
            while (s.ts.size > 1 && s.ts.first() < tS - HISTORY_S - EPS) {
                s.ts.removeAt(0)
                s.ds.removeAt(0)
            }
            if (s.active) {
                if (d <= 0.0) {
                    val since = s.insideSinceS ?: tS.also { s.insideSinceS = it }
                    if (tS - since >= RELEASE_HOLD_S - EPS) {
                        s.active = false
                        s.confirm = 0
                        s.insideSinceS = null
                        continue
                    }
                } else {
                    s.insideSinceS = null
                }
                ids += tr.id
                continue
            }
            if (tr.id == leadId) {
                s.confirm = 0
                continue
            }
            val tlc = timeToLineCrossingS(s.ts, s.ds, d)
            val rangeOk = tr.rangeM?.let { it <= RANGE_MAX_M } == true
            val ttcOk = tr.ttcS?.let { it <= TTC_MAX_S } == true
            val candidate = d > 0.0 && d <= ADJACENT_MAX_M && tlc != null && tlc <= TLC_MAX_S && (rangeOk || ttcOk)
            s.confirm = if (candidate) s.confirm + 1 else 0
            if (s.confirm >= CONFIRM_FRAMES && tlc != null) {
                s.active = true
                s.insideSinceS = null
                ids += tr.id
                started += CutInEvent(tr.id, tS, tlc, tr.rangeM)
            }
        }
        return if (ids.isEmpty() && started.isEmpty()) CutInFrame.EMPTY else CutInFrame(ids, started)
    }

    companion object {
        const val TLC_MAX_S = 1.0
        const val RANGE_MAX_M = 30.0
        const val TTC_MAX_S = 3.0
        const val CONFIRM_FRAMES = 3
        const val HISTORY_S = 0.6
        /** lane width at every y (px -> m) */
        const val LANE_WIDTH_M = 3.5
        /** adjacent lane: the gap to the ego boundary is at most half a lane width (1.75 m = half of [LANE_WIDTH_M]) */
        const val ADJACENT_MAX_M = 1.75
        const val MIN_SAMPLES = 3
        /** the warning is kept this long after d <= 0 */
        const val RELEASE_HOLD_S = 1.0
        /** a lane narrower than this at the box bottom gives no lateral gap */
        const val MIN_LANE_WIDTH_PX = 1f
        private const val EPS = 1e-9

        /** Same classes as the lead selection (LeadSelector.VEHICLE). */
        val CLASSES = setOf("car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian")

        /**
         * Signed lateral gap (m) of the box bottom-centre ([x], [y]) to the nearer ego boundary at [y]: > 0 outside the lane, <= 0 inside;
         * null when either boundary has no point or the lane is narrower than [MIN_LANE_WIDTH_PX] there.
         */
        fun lateralGapM(ego: LaneBoundary, x: Float, y: Float): Double? {
            val xl = interpX(ego.left, y) ?: return null
            val xr = interpX(ego.right, y) ?: return null
            val lo = minOf(xl, xr)
            val hi = maxOf(xl, xr)
            val width = (hi - lo).toDouble()
            if (width < MIN_LANE_WIDTH_PX) return null
            val px = when {
                x < lo -> (lo - x).toDouble()
                x > hi -> (x - hi).toDouble()
                else -> -minOf(x - lo, hi - x).toDouble()
            }
            return px * LANE_WIDTH_M / width
        }

        /** Least-squares slope of [ds] over [ts] (units per s); null with < [MIN_SAMPLES] samples or no time spread. */
        fun slope(ts: List<Double>, ds: List<Double>): Double? {
            val n = ts.size
            if (n < MIN_SAMPLES || ds.size != n) return null
            val tm = ts.average()
            val dm = ds.average()
            var num = 0.0
            var den = 0.0
            for (i in 0 until n) {
                val dt = ts[i] - tm
                num += dt * (ds[i] - dm)
                den += dt * dt
            }
            return if (den <= 1e-12) null else num / den
        }

        /** TLC = d / -v for the closing case (v < 0), else null. */
        fun timeToLineCrossingS(ts: List<Double>, ds: List<Double>, d: Double): Double? {
            val v = slope(ts, ds) ?: return null
            return if (v < 0.0) d / -v else null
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
