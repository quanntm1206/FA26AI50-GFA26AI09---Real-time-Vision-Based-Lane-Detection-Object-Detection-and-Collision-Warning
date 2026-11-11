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
)

class SimpleTracker(
    private val iouThresh: Float = 0.3f,
    private val maxAge: Int = 5,
) {
    private var nextId = 1
    private val tracks = LinkedHashMap<Int, Track>()

    fun update(detections: List<DetBox>): List<Track> {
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
        }
        for (tid in unmatchedTrk) {
            val prev = tracks[tid]!!
            val age = prev.age + 1
            if (age <= maxAge) next[tid] = prev.copy(age = age)
        }
        for (det in remaining) {
            val id = nextId++
            next[id] = Track(id, det, age = 0, hits = 1)
        }
        tracks.clear()
        tracks.putAll(next)
        // Missed tracks stay in memory up to maxAge frames only to keep their id across short detection gaps; they are not
        // returned: their box is the frozen box of the last detection (no motion model), which drew a "ghost" box where the
        // car had been and fed a constant height to range / TTC (app_test_protocol_v1 amendment 2; 46 % of A1_r1 track rows).
        return tracks.values.filter { it.age == 0 }
    }

    fun clear() {
        tracks.clear()
        nextId = 1
    }
}
