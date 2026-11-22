package com.fa26ai71.adas.proto

data class Track(
    val id: Int,
    val box: DetBox,
    val age: Int,
    val hits: Int,
    val rangeM: Double? = null,
    val rangeSigmaM: Double? = null,
    /** True: draw thin/grey; excluded from range/lead. */
    val decorative: Boolean = false,
    val vehicleTypeLabel: String? = null,
    val vehicleTypeConf: Double? = null,
    /** True: box extrapolated by [SimpleTracker.predict] on a frame without detection (display / association only, never range / TTC). */
    val predicted: Boolean = false,
)

class SimpleTracker(
    private val iouThresh: Float = 0.3f,
    private val maxAge: Int = 5,
    /** app_fps_protocol_v1 amendment 1: consecutive [predict] calls a track may be extrapolated before it is no longer returned. */
    private val maxPredictFrames: Int = 2,
) : ObjectTracker {
    private var nextId = 1
    private val tracks = LinkedHashMap<Int, Track>()
    /** Last detected box, per-frame velocity EMA [dcx, dcy, dw, dh] and consecutive predictions of each track. */
    private val lastReal = HashMap<Int, DetBox>()
    private val vel = HashMap<Int, FloatArray>()
    private val predCount = HashMap<Int, Int>()

    override fun update(detections: List<DetBox>): List<Track> {
        val detList = detections
        val unmatchedTrk = tracks.keys.toMutableSet()
        val assignments = ArrayList<Pair<Int, DetBox>>()
        val cand = ArrayList<Triple<Float, Int, Int>>()
        for ((tid, trk) in tracks) {
            for ((di, det) in detList.withIndex()) {
                val ov = YoloDecode.iou(trk.box, det)
                if (ov >= iouThresh) cand += Triple(ov, tid, di)
            }
        }
        cand.sortByDescending { it.first }
        val usedDet = HashSet<Int>()
        val usedTrk = HashSet<Int>()
        for ((_, tid, di) in cand) {
            if (tid in usedTrk || di in usedDet) continue
            usedTrk += tid
            usedDet += di
            unmatchedTrk.remove(tid)
            assignments += tid to detList[di]
        }
        val remaining = detList.filterIndexed { i, _ -> i !in usedDet }
        val next = LinkedHashMap<Int, Track>()
        for ((tid, det) in assignments) {
            val prev = tracks[tid]!!
            next[tid] = Track(tid, det, age = 0, hits = prev.hits + 1, prev.rangeM, prev.rangeSigmaM)
            lastReal[tid]?.let { r ->
                val n = (predCount[tid] ?: 0) + 1           // frames since the last detection of this track
                val d = floatArrayOf((det.cx - r.cx) / n, (det.cy - r.cy) / n, (det.w - r.w) / n, (det.h - r.h) / n)
                vel[tid] = vel[tid]?.let { v -> FloatArray(4) { 0.5f * v[it] + 0.5f * d[it] } } ?: d
            }
            lastReal[tid] = det
            predCount[tid] = 0
        }
        for (tid in unmatchedTrk) {
            val prev = tracks[tid]!!
            val age = prev.age + 1
            if (age <= maxAge) next[tid] = prev.copy(age = age)
        }
        for (det in remaining) {
            val id = nextId++
            next[id] = Track(id, det, age = 0, hits = 1)
            lastReal[id] = det
            predCount[id] = 0
        }
        tracks.clear()
        tracks.putAll(next)
        for (gone in lastReal.keys - tracks.keys) { lastReal.remove(gone); vel.remove(gone); predCount.remove(gone) }
        // Missed tracks stay in memory up to maxAge frames only to keep their id across short detection gaps; they are not
        // returned: their box is the frozen box of the last detection (no motion model), which drew a "ghost" box where the
        // car had been and fed a constant height to range / TTC (app_test_protocol_v1 amendment 2; 46 % of A1_r1 track rows).
        return tracks.values.filter { it.age == 0 }
    }

    /**
     * Frame without detection (app_fps_protocol_v1 amendment 1, detector keyframes): moves each track that was detected on its last
     * update by its velocity EMA (constant velocity), for at most [maxPredictFrames] consecutive calls; returns those tracks with
     * predicted = true. The moved box is stored, so the next [update] associates against it. No hits, no age change.
     */
    override fun predict(): List<Track> {
        val out = ArrayList<Track>()
        for ((tid, trk) in tracks) {
            if (trk.age != 0) continue
            val n = (predCount[tid] ?: 0) + 1
            predCount[tid] = n
            if (n > maxPredictFrames) continue
            val v = vel[tid] ?: floatArrayOf(0f, 0f, 0f, 0f)
            val b = trk.box
            val cx = b.cx + v[0]; val cy = b.cy + v[1]
            val w = (b.w + v[2]).coerceAtLeast(1f); val h = (b.h + v[3]).coerceAtLeast(1f)
            val moved = trk.copy(box = b.copy(x1 = cx - w / 2f, y1 = cy - h / 2f, x2 = cx + w / 2f, y2 = cy + h / 2f), predicted = true)
            tracks[tid] = moved
            out += moved
        }
        return out
    }

    override fun clear() {
        tracks.clear()
        lastReal.clear(); vel.clear(); predCount.clear()
        nextId = 1
    }
}
