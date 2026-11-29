package com.fa26ai71.adas.proto

/**
 * app_fps_protocol_v1 amendment 29 (extra `tracker=bt`): Kotlin port of Ultralytics 8.4.171 `BYTETracker` with the `bytetrack.yaml` defaults
 * (track_high_thresh 0.25, track_low_thresh 0.1, new_track_thresh 0.25, track_buffer 30, match_thresh 0.8, fuse_score true), without GMC and
 * without ReID: [KalmanXYAH] (8 states x, y, a, h and velocities, same std weights), the STrack lifecycle (tracked / lost / removed,
 * activate / re_activate / update; a track created on the first frame is activated at once, later ones after their first re-match),
 * `max_time_lost = track_buffer`, the three association stages (high scores + lost tracks with fused IoU cost at 0.8, low scores against the
 * remaining tracked tracks at IoU cost 0.5, unconfirmed tracks against the remaining high scores at 0.7), `joint_stracks` /
 * `sub_stracks` / `remove_duplicate_stracks` in the order of BYTETracker.update. IoU and fused costs are float32 as in the reference, the
 * Kalman filter is float64.
 *
 * The pool merge order (lost tracks are filtered by the removed list of the earlier frames, so a track removed on frame f is still offered to
 * the association of frame f + 1) is the one of ByteTrack / Ultralytics 8.3; `trackers/utils/stracks.py` of 8.4.171 was not in `.kiro_ref`.
 *
 * Linear assignment ([linearAssignment]) is the exact minimum-cost rectangular assignment with the cutoff semantics of
 * `lap.lapjv(extend_cost=True, cost_limit=thresh)`: Hungarian on the (n + m) padded matrix, a pair is matched only if its cost <= thresh.
 *
 * API as [SimpleTracker]: [update] returns one [Track] per input detection, in input order, with the raw detector box. The id is the ByteTrack
 * track id when BYTETracker outputs that detection on this frame (its output column `idx`), otherwise a fresh id of a separate counter that
 * starts at [FRESH_ID_BASE] and never collides with a ByteTrack id. hits = tracklet_len + 1 (ByteTrack ids) or 1 (fresh ids). [predict] is the
 * constant-velocity extrapolation of [SimpleTracker.predict] applied to the tracks of the last call; the Kalman state is not touched.
 */
class ByteTrackLite(
    private val trackHighThresh: Float = 0.25f,
    private val trackLowThresh: Float = 0.1f,
    private val newTrackThresh: Float = 0.25f,
    trackBuffer: Int = 30,
    private val matchThresh: Double = 0.8,
    private val fuseScore: Boolean = true,
    /** consecutive [predict] calls a track may be extrapolated before it is no longer returned (as [SimpleTracker]) */
    private val maxPredictFrames: Int = 2,
    /**
     * amendment 29 `tracker=bt_k`: return BYTETracker's output box (the Kalman state after the update, what Ultralytics model.track()
     * returns and the PC pipeline logs) for the detections it outputs, instead of the raw detector box. Offline (phone KITTI, mirror
     * replay) the Kalman box is what removes the TTC dips of the raw boxes.
     */
    private val kalmanBox: Boolean = false,
) : ObjectTracker {
    private val maxFramesLost = trackBuffer
    private val kalman = KalmanXYAH()
    private var frameId = 0
    private var nextTrackId = 0                 // BaseTrack._count of this instance; ids start at 1
    private var nextFreshId = FRESH_ID_BASE
    private var trackedStracks = ArrayList<STrack>()
    private var lostStracks = ArrayList<STrack>()
    private var removedStracks = ArrayList<STrack>()

    /** Tracks returned by the last [update] / [predict], by id: source of rangeM / rangeSigmaM and of the boxes [predict] moves. */
    private var lastTracks = LinkedHashMap<Int, Track>()
    /** Last detected box, per-frame velocity EMA [dcx, dcy, dw, dh] and consecutive predictions of each id (as [SimpleTracker]). */
    private val lastReal = HashMap<Int, DetBox>()
    private val vel = HashMap<Int, FloatArray>()
    private val predCount = HashMap<Int, Int>()

    override fun update(detections: List<DetBox>): List<Track> {
        frameId++
        val activated = ArrayList<STrack>()
        val refind = ArrayList<STrack>()
        val lostNow = ArrayList<STrack>()
        val removedNow = ArrayList<STrack>()

        // _split_detections: degenerate boxes are dropped, scores split at track_high_thresh / track_low_thresh
        val high = ArrayList<STrack>()
        val low = ArrayList<STrack>()
        for ((i, d) in detections.withIndex()) {
            val w = d.x2 - d.x1
            val h = d.y2 - d.y1
            if (!(w > 0f && h > 0f)) continue
            if (d.score >= trackHighThresh) high += STrack(d, i)
            else if (d.score > trackLowThresh && d.score < trackHighThresh) low += STrack(d, i)
        }

        val unconfirmed = ArrayList<STrack>()
        val confirmed = ArrayList<STrack>()
        for (t in trackedStracks) {
            if (t.isActivated) confirmed += t else unconfirmed += t
        }
        val pool = jointStracks(confirmed, lostStracks)
        multiPredict(pool)

        // first association: high-score detections against tracked + lost tracks
        val first = linearAssignment(dists(pool, high), matchThresh, high.size)
        applyMatches(first.matches, pool, high, activated, refind)

        // second association: low-score detections against the still unmatched tracks that were tracked (IoU only)
        val rTracked = first.unmatchedA.map { pool[it] }.filter { it.state == BtState.TRACKED }
        val unmatchedR: List<Int>
        if (rTracked.isNotEmpty() && low.isNotEmpty()) {
            val second = linearAssignment(iouDistance(rTracked, low), 0.5, low.size)
            applyMatches(second.matches, rTracked, low, activated, refind)
            unmatchedR = second.unmatchedA
        } else {
            unmatchedR = rTracked.indices.toList()
        }
        for (i in unmatchedR) {
            val t = rTracked[i]
            if (t.state != BtState.LOST) {
                t.state = BtState.LOST
                lostNow += t
            }
        }

        // unconfirmed tracks against the high-score detections left over
        val rest = first.unmatchedB.map { high[it] }
        val unmatchedRest: List<Int>
        if (unconfirmed.isEmpty()) {
            unmatchedRest = rest.indices.toList()
        } else {
            val third = linearAssignment(dists(unconfirmed, rest), 0.7, rest.size)
            for ((ti, di) in third.matches) {
                unconfirmed[ti].update(rest[di], frameId)
                activated += unconfirmed[ti]
            }
            for (ti in third.unmatchedA) {
                unconfirmed[ti].state = BtState.REMOVED
                removedNow += unconfirmed[ti]
            }
            unmatchedRest = third.unmatchedB
        }

        // new tracks
        for (di in unmatchedRest) {
            val t = rest[di]
            if (t.score < newTrackThresh) continue
            t.activate(kalman, frameId, ++nextTrackId)
            activated += t
        }

        // lost tracks past the buffer
        for (t in lostStracks) {
            if (frameId - t.frameId > maxFramesLost) {
                t.state = BtState.REMOVED
                removedNow += t
            }
        }

        // merge_track_pools
        var tracked = trackedStracks.filterTo(ArrayList()) { it.state == BtState.TRACKED }
        tracked = jointStracks(tracked, activated)
        tracked = jointStracks(tracked, refind)
        var lost = subStracks(lostStracks, tracked)
        lost.addAll(lostNow)
        lost = subStracks(lost, removedStracks)
        val dedup = removeDuplicateStracks(tracked, lost)
        trackedStracks = dedup.first
        lostStracks = dedup.second
        removedStracks.addAll(removedNow)
        if (removedStracks.size > 1000) removedStracks = ArrayList(removedStracks.subList(removedStracks.size - 999, removedStracks.size))

        return output(detections)
    }

    /** Output rows of BYTETracker.update (activated tracked tracks, column idx = detection index) mapped back on the input detections. */
    private fun output(detections: List<DetBox>): List<Track> {
        val byIdx = HashMap<Int, STrack>()
        for (t in trackedStracks) if (t.isActivated && t.frameId == frameId) byIdx[t.idx] = t
        val prev = lastTracks
        val next = LinkedHashMap<Int, Track>()
        val out = ArrayList<Track>(detections.size)
        val alive = HashSet<Int>()
        for ((i, det) in detections.withIndex()) {
            val st = byIdx[i]
            val track: Track
            if (st != null) {
                val old = prev[st.trackId]
                val box = if (kalmanBox) st.xyxy().let { k -> det.copy(x1 = k[0], y1 = k[1], x2 = k[2], y2 = k[3]) } else det
                track = Track(st.trackId, box, age = 0, hits = st.trackletLen + 1, old?.rangeM, old?.rangeSigmaM)
                lastReal[st.trackId]?.let { r ->
                    val n = (predCount[st.trackId] ?: 0) + 1          // updates + predictions since the last detection of this id
                    val d = floatArrayOf((det.cx - r.cx) / n, (det.cy - r.cy) / n, (det.w - r.w) / n, (det.h - r.h) / n)
                    vel[st.trackId] = vel[st.trackId]?.let { v -> FloatArray(4) { 0.5f * v[it] + 0.5f * d[it] } } ?: d
                }
            } else {
                track = Track(nextFreshId++, det, age = 0, hits = 1)
            }
            lastReal[track.id] = det
            predCount[track.id] = 0
            next[track.id] = track
            alive += track.id
            out += track
        }
        for (t in trackedStracks) alive += t.trackId
        for (t in lostStracks) alive += t.trackId
        lastReal.keys.retainAll(alive)
        vel.keys.retainAll(alive)
        predCount.keys.retainAll(alive)
        lastTracks = next
        return out
    }

    /**
     * Frame without detection (detector keyframes), as [SimpleTracker.predict]: moves each track of the last [update] by its velocity EMA for
     * at most [maxPredictFrames] consecutive calls; returns those tracks with predicted = true. The moved box is stored for the next call.
     * The Kalman state is not touched.
     */
    override fun predict(): List<Track> {
        val out = ArrayList<Track>()
        for ((tid, trk) in lastTracks) {
            if (trk.age != 0) continue
            val n = (predCount[tid] ?: 0) + 1
            predCount[tid] = n
            if (n > maxPredictFrames) continue
            val v = vel[tid] ?: floatArrayOf(0f, 0f, 0f, 0f)
            val b = trk.box
            val cx = b.cx + v[0]; val cy = b.cy + v[1]
            val w = (b.w + v[2]).coerceAtLeast(1f); val h = (b.h + v[3]).coerceAtLeast(1f)
            val moved = trk.copy(box = b.copy(x1 = cx - w / 2f, y1 = cy - h / 2f, x2 = cx + w / 2f, y2 = cy + h / 2f), predicted = true)
            lastTracks[tid] = moved
            out += moved
        }
        return out
    }

    override fun clear() {
        frameId = 0
        nextTrackId = 0
        nextFreshId = FRESH_ID_BASE
        trackedStracks = ArrayList()
        lostStracks = ArrayList()
        removedStracks = ArrayList()
        lastTracks = LinkedHashMap()
        lastReal.clear(); vel.clear(); predCount.clear()
    }

    // ---- association helpers (BYTETracker / matching.py) ------------------------------------------------------------------------------

    private fun multiPredict(tracks: List<STrack>) {
        for (t in tracks) {
            val m = t.mean!!.copyOf()
            if (t.state != BtState.TRACKED) m[7] = 0.0
            val p = kalman.predict(m, t.cov!!)
            t.mean = p.mean
            t.cov = p.cov
        }
    }

    /** get_dists: IoU distance, fused with the detection scores when fuse_score. */
    private fun dists(tracks: List<STrack>, dets: List<STrack>): Array<FloatArray> {
        val d = iouDistance(tracks, dets)
        return if (fuseScore) fuseCost(d, dets) else d
    }

    private fun applyMatches(matches: List<IntArray>, pool: List<STrack>, dets: List<STrack>, activated: MutableList<STrack>, refind: MutableList<STrack>) {
        for (m in matches) {
            val track = pool[m[0]]
            val det = dets[m[1]]
            if (track.state == BtState.TRACKED) {
                track.update(det, frameId)
                activated += track
            } else {
                track.reActivate(det, frameId)
                refind += track
            }
        }
    }

    companion object {
        /** Fresh ids (detections ByteTrack does not output) start here: far above any ByteTrack id of one session. */
        const val FRESH_ID_BASE = 1_000_000_000

        private const val EPS = 1e-7f

        /** matching.iou_distance: 1 - IoU of the xyxy boxes (float32; bbox_ioa(iou=True)). */
        internal fun iouDistance(a: List<STrack>, b: List<STrack>): Array<FloatArray> {
            val ab = a.map { it.xyxy() }
            val bb = b.map { it.xyxy() }
            return Array(a.size) { i ->
                val p = ab[i]
                val areaA = (p[2] - p[0]) * (p[3] - p[1])
                FloatArray(b.size) { j ->
                    val q = bb[j]
                    val iw = (minOf(p[2], q[2]) - maxOf(p[0], q[0])).coerceAtLeast(0f)
                    val ih = (minOf(p[3], q[3]) - maxOf(p[1], q[1])).coerceAtLeast(0f)
                    val inter = iw * ih
                    val areaB = (q[2] - q[0]) * (q[3] - q[1])
                    val iou = inter / (areaB + areaA - inter + EPS)
                    1f - iou
                }
            }
        }

        /** matching.fuse_score: 1 - (1 - cost) * detection score. */
        internal fun fuseCost(cost: Array<FloatArray>, dets: List<STrack>): Array<FloatArray> =
            Array(cost.size) { i -> FloatArray(dets.size) { j -> 1f - (1f - cost[i][j]) * dets[j].score } }

        /** Result of [linearAssignment]: matched (row, col) pairs by ascending row, unmatched rows and columns ascending. */
        class Assignment(val matches: List<IntArray>, val unmatchedA: List<Int>, val unmatchedB: List<Int>)

        /**
         * matching.linear_assignment with lap.lapjv(extend_cost=True, cost_limit=thresh): minimum total cost over all partial assignments
         * where an unmatched row and an unmatched column together cost [thresh] (Hungarian on the (n + m) padded matrix); a pair is matched
         * only if its cost <= [thresh].
         */
        fun linearAssignment(cost: Array<FloatArray>, thresh: Double, cols: Int = cost.firstOrNull()?.size ?: 0): Assignment {
            val n = cost.size
            // with no rows the column count cannot come from cost[0]: every column (detection) is unmatched (fix of the review 2026-11-22)
            val m = cols
            if (n == 0 || m == 0) return Assignment(emptyList(), (0 until n).toList(), (0 until m).toList())
            val size = n + m
            val half = thresh / 2.0
            val padded = Array(size) { i ->
                DoubleArray(size) { j ->
                    when {
                        i < n && j < m -> cost[i][j].let { c -> if (c.isNaN()) 1.0 else c.toDouble() }
                        i >= n && j >= m -> 0.0
                        else -> half
                    }
                }
            }
            val rowToCol = hungarian(padded)
            val matches = ArrayList<IntArray>()
            val usedCol = BooleanArray(m)
            val usedRow = BooleanArray(n)
            for (i in 0 until n) {
                val j = rowToCol[i]
                if (j < m && cost[i][j].toDouble() <= thresh) {
                    matches += intArrayOf(i, j)
                    usedRow[i] = true
                    usedCol[j] = true
                }
            }
            return Assignment(matches, (0 until n).filter { !usedRow[it] }, (0 until m).filter { !usedCol[it] })
        }

        /** Square minimum-cost assignment (Kuhn-Munkres with potentials, O(n^3)); returns the column of each row. */
        private fun hungarian(a: Array<DoubleArray>): IntArray {
            val n = a.size
            val inf = Double.POSITIVE_INFINITY
            val u = DoubleArray(n + 1)
            val v = DoubleArray(n + 1)
            val p = IntArray(n + 1)
            val way = IntArray(n + 1)
            for (i in 1..n) {
                p[0] = i
                var j0 = 0
                val minv = DoubleArray(n + 1) { inf }
                val used = BooleanArray(n + 1)
                do {
                    used[j0] = true
                    val i0 = p[j0]
                    var delta = inf
                    var j1 = 0
                    for (j in 1..n) {
                        if (used[j]) continue
                        val cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                        if (cur < minv[j]) { minv[j] = cur; way[j] = j0 }
                        if (minv[j] < delta) { delta = minv[j]; j1 = j }
                    }
                    for (j in 0..n) {
                        if (used[j]) { u[p[j]] += delta; v[j] -= delta } else minv[j] -= delta
                    }
                    j0 = j1
                } while (p[j0] != 0)
                do {
                    val j1 = way[j0]
                    p[j0] = p[j1]
                    j0 = j1
                } while (j0 != 0)
            }
            val rowToCol = IntArray(n)
            for (j in 1..n) rowToCol[p[j] - 1] = j - 1
            return rowToCol
        }

        /** joint_stracks: [a] then the tracks of [b] whose id is not in [a]. */
        private fun jointStracks(a: List<STrack>, b: List<STrack>): ArrayList<STrack> {
            val exists = HashSet<Int>()
            val res = ArrayList<STrack>()
            for (t in a) { exists += t.trackId; res += t }
            for (t in b) if (exists.add(t.trackId)) res += t
            return res
        }

        /** sub_stracks: the tracks of [a] whose id is not in [b]. */
        private fun subStracks(a: List<STrack>, b: List<STrack>): ArrayList<STrack> {
            val ids = b.mapTo(HashSet()) { it.trackId }
            return a.filterTo(ArrayList()) { it.trackId !in ids }
        }

        /** remove_duplicate_stracks: of every (tracked, lost) pair with IoU distance < 0.15 the one that lived shorter is dropped. */
        private fun removeDuplicateStracks(a: List<STrack>, b: List<STrack>): Pair<ArrayList<STrack>, ArrayList<STrack>> {
            val pdist = iouDistance(a, b)
            val dupA = HashSet<Int>()
            val dupB = HashSet<Int>()
            for (p in a.indices) for (q in b.indices) {
                if (pdist[p][q] < 0.15f) {
                    val timeP = a[p].frameId - a[p].startFrame
                    val timeQ = b[q].frameId - b[q].startFrame
                    if (timeP > timeQ) dupB += q else dupA += p
                }
            }
            return Pair(a.filterIndexedTo(ArrayList()) { i, _ -> i !in dupA }, b.filterIndexedTo(ArrayList()) { i, _ -> i !in dupB })
        }
    }
}

/** basetrack.TrackState (New is a track that was never activated). */
internal object BtState {
    const val NEW = 0
    const val TRACKED = 1
    const val LOST = 2
    const val REMOVED = 3
}

/** Mean / covariance (8 x 8, row-major) of a [KalmanXYAH] state. */
internal class KfState(val mean: DoubleArray, val cov: DoubleArray)

/** kalman_filter.KalmanFilterXYAH: constant-velocity model on (x, y, a, h), position std 1/20, velocity std 1/160 of the box height. */
internal class KalmanXYAH {
    fun initiate(z: DoubleArray): KfState {
        val h = z[3]
        val mean = doubleArrayOf(z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0, 0.0)
        val std = doubleArrayOf(2 * W_POS * h, 2 * W_POS * h, 1e-2, 2 * W_POS * h, 10 * W_VEL * h, 10 * W_VEL * h, 1e-5, 10 * W_VEL * h)
        val cov = DoubleArray(64)
        for (i in 0 until 8) cov[i * 8 + i] = std[i] * std[i]
        return KfState(mean, cov)
    }

    /** One step of x' = F x, P' = F P F^T + Q (dt = 1); Q from the height of [mean]. */
    fun predict(mean: DoubleArray, cov: DoubleArray): KfState {
        val h = mean[3]
        val std = doubleArrayOf(W_POS * h, W_POS * h, 1e-2, W_POS * h, W_VEL * h, W_VEL * h, 1e-5, W_VEL * h)
        val m = DoubleArray(8) { if (it < 4) mean[it] + mean[it + 4] else mean[it] }
        val fp = DoubleArray(64)
        for (r in 0 until 8) for (c in 0 until 8) fp[r * 8 + c] = cov[r * 8 + c] + (if (r < 4) cov[(r + 4) * 8 + c] else 0.0)
        val out = DoubleArray(64)
        for (r in 0 until 8) for (c in 0 until 8) out[r * 8 + c] = fp[r * 8 + c] + (if (c < 4) fp[r * 8 + c + 4] else 0.0)
        for (i in 0 until 8) out[i * 8 + i] += std[i] * std[i]
        return KfState(m, out)
    }

    /** Correction with the measurement [z] = (x, y, a, h). */
    fun update(mean: DoubleArray, cov: DoubleArray, z: DoubleArray): KfState {
        val h = mean[3]
        val s = Array(4) { r -> DoubleArray(4) { c -> cov[r * 8 + c] } }
        val std = doubleArrayOf(W_POS * h, W_POS * h, 1e-1, W_POS * h)
        for (i in 0 until 4) s[i][i] += std[i] * std[i]
        val b = Array(4) { r -> DoubleArray(8) { k -> cov[k * 8 + r] } }          // (P[:, :4])^T
        val x = solve(s, b)                                                         // S^-1 P[:, :4]^T, 4 x 8
        val gain = Array(8) { k -> DoubleArray(4) { r -> x[r][k] } }               // K = P[:, :4] S^-1 (S symmetric)
        val innov = DoubleArray(4) { z[it] - mean[it] }
        val newMean = DoubleArray(8) { k -> mean[k] + (0 until 4).sumOf { r -> innov[r] * gain[k][r] } }
        val ks = Array(8) { k -> DoubleArray(4) { c -> (0 until 4).sumOf { r -> gain[k][r] * s[r][c] } } }
        val newCov = DoubleArray(64)
        for (r in 0 until 8) for (c in 0 until 8) newCov[r * 8 + c] = cov[r * 8 + c] - (0 until 4).sumOf { j -> ks[r][j] * gain[c][j] }
        return KfState(newMean, newCov)
    }

    /** Solves a X = b by Gauss-Jordan elimination with partial pivoting (a: n x n, b: n x k). */
    private fun solve(a: Array<DoubleArray>, b: Array<DoubleArray>): Array<DoubleArray> {
        val n = a.size
        val k = b[0].size
        val m = Array(n) { i -> DoubleArray(n + k) { j -> if (j < n) a[i][j] else b[i][j - n] } }
        for (col in 0 until n) {
            var piv = col
            for (r in col + 1 until n) if (kotlin.math.abs(m[r][col]) > kotlin.math.abs(m[piv][col])) piv = r
            val tmp = m[col]; m[col] = m[piv]; m[piv] = tmp
            val d = m[col][col]
            for (j in 0 until n + k) m[col][j] /= d
            for (r in 0 until n) {
                if (r == col) continue
                val f = m[r][col]
                if (f == 0.0) continue
                for (j in 0 until n + k) m[r][j] -= f * m[col][j]
            }
        }
        return Array(n) { i -> DoubleArray(k) { j -> m[i][n + j] } }
    }

    private companion object {
        const val W_POS = 1.0 / 20
        const val W_VEL = 1.0 / 160
    }
}

/**
 * byte_tracker.STrack: a detection (mean == null) or a track with a Kalman state. [idx] is the detection index of the last match. The detection
 * box is kept as float32 tlwh like the reference (`_tlwh`).
 */
internal class STrack(det: DetBox, var idx: Int) {
    var score: Float = det.score
    private val tlwh0: FloatArray
    var mean: DoubleArray? = null
    var cov: DoubleArray? = null
    var isActivated = false
    var trackletLen = 0
    var state = BtState.NEW
    var trackId = 0
    var frameId = 0
    var startFrame = 0

    init {
        // Boxes.xywh (float32), then xywh2ltwh in float64 and the cast to float32 of STrack.__init__
        val xc = (det.x1 + det.x2) / 2f
        val yc = (det.y1 + det.y2) / 2f
        val w = det.x2 - det.x1
        val h = det.y2 - det.y1
        tlwh0 = floatArrayOf((xc.toDouble() - w.toDouble() / 2.0).toFloat(), (yc.toDouble() - h.toDouble() / 2.0).toFloat(), w, h)
    }

    /** convert_coords(tlwh) of a detection: (cx, cy, a, h), computed in float32 like numpy. */
    private fun xyah(): DoubleArray {
        val cx = tlwh0[0] + tlwh0[2] / 2f
        val cy = tlwh0[1] + tlwh0[3] / 2f
        val a = tlwh0[2] / tlwh0[3]
        return doubleArrayOf(cx.toDouble(), cy.toDouble(), a.toDouble(), tlwh0[3].toDouble())
    }

    /** (x1, y1, x2, y2) as float32: from the Kalman mean once there is one, else from the detection. */
    fun xyxy(): FloatArray {
        val m = mean ?: return floatArrayOf(tlwh0[0], tlwh0[1], tlwh0[0] + tlwh0[2], tlwh0[1] + tlwh0[3])
        val hh = m[3]
        val ww = m[2] * hh
        val l = m[0] - ww / 2.0
        val t = m[1] - hh / 2.0
        return floatArrayOf(l.toFloat(), t.toFloat(), (l + ww).toFloat(), (t + hh).toFloat())
    }

    fun activate(kf: KalmanXYAH, frame: Int, id: Int) {
        trackId = id
        val s = kf.initiate(xyah())
        mean = s.mean
        cov = s.cov
        trackletLen = 0
        state = BtState.TRACKED
        if (frame == 1) isActivated = true
        frameId = frame
        startFrame = frame
    }

    fun reActivate(newTrack: STrack, frame: Int) {
        val s = KF.update(mean!!, cov!!, newTrack.xyah())
        mean = s.mean
        cov = s.cov
        trackletLen = 0
        state = BtState.TRACKED
        isActivated = true
        frameId = frame
        score = newTrack.score
        idx = newTrack.idx
    }

    fun update(newTrack: STrack, frame: Int) {
        frameId = frame
        trackletLen++
        val s = KF.update(mean!!, cov!!, newTrack.xyah())
        mean = s.mean
        cov = s.cov
        state = BtState.TRACKED
        isActivated = true
        score = newTrack.score
        idx = newTrack.idx
    }

    private companion object {
        /** The filter is stateless (shared_kalman in the reference). */
        val KF = KalmanXYAH()
    }
}
