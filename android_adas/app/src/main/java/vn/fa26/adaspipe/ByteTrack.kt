package vn.fa26.adaspipe

import org.json.JSONObject
import kotlin.math.max
import kotlin.math.min

/**
 * Port of ultralytics 8.4.171 `trackers/byte_tracker.py` (BYTETracker + STrack + KalmanFilterXYAH) and
 * `trackers/utils/{matching,stracks}.py`, bytetrack.yaml parameters, no GMC / ReID. Output boxes are the Kalman
 * state of each activated track (as ultralytics `track()` returns), conf/cls = last matched detection.
 * Linear assignment = lap.lapjv(extend_cost=True, cost_limit=thresh), solved with the Hungarian method on the same
 * extended matrix (lapjv and Hungarian both return an optimal assignment; ties may break differently).
 */
class ByteTrack(p: JSONObject) {
    private val high = p.getDouble("track_high_thresh")
    private val low = p.getDouble("track_low_thresh")
    private val newThr = p.getDouble("new_track_thresh")
    private val maxLost = p.getInt("track_buffer")
    private val matchThr = p.getDouble("match_thresh")
    private val fuse = p.getBoolean("fuse_score")

    enum class State { New, Tracked, Lost, Removed }

    inner class STrack(tlwh: DoubleArray, var score: Double, var cls: Int) {
        val tlwh0 = tlwh
        var mean: DoubleArray? = null
        var cov: Array<DoubleArray>? = null
        var activated = false
        var state = State.New
        var trackId = 0
        var frameId = 0
        var startFrame = 0

        fun tlwh(): DoubleArray {
            val m = mean ?: return tlwh0.copyOf()
            val w = m[2] * m[3]; val h = m[3]
            return doubleArrayOf(m[0] - w / 2, m[1] - h / 2, w, h)
        }
        fun xyxy(): DoubleArray = tlwh().let { doubleArrayOf(it[0], it[1], it[0] + it[2], it[1] + it[3]) }

        fun activate(fid: Int) {
            trackId = ++count
            val (m, c) = Kf.initiate(xyah(tlwh0)); mean = m; cov = c
            state = State.Tracked
            if (fid == 1) activated = true
            frameId = fid; startFrame = fid
        }
        fun update(d: STrack, fid: Int) {
            frameId = fid
            val (m, c) = Kf.update(mean!!, cov!!, xyah(d.tlwh())); mean = m; cov = c
            state = State.Tracked; activated = true
            score = d.score; cls = d.cls
        }
        fun reActivate(d: STrack, fid: Int) = update(d, fid)
    }

    private var count = 0
    private var frame = 0
    private var tracked = mutableListOf<STrack>()
    private var lost = mutableListOf<STrack>()
    private var removed = mutableListOf<STrack>()

    /** dets in frame pixels; returns activated tracks (box = Kalman state). */
    fun update(dets: List<Det>): List<STrack> {
        frame++
        val activatedL = mutableListOf<STrack>(); val refind = mutableListOf<STrack>()
        val lostL = mutableListOf<STrack>(); val removedL = mutableListOf<STrack>()
        fun mk(d: Det) = STrack(doubleArrayOf(d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]), d.score, d.cls)
        val valid = dets.filter { it.box[2] - it.box[0] > 0 && it.box[3] - it.box[1] > 0 }
        val detections = valid.filter { it.score >= high }.map(::mk)
        val second = valid.filter { it.score > low && it.score < high }.map(::mk)

        val unconfirmed = tracked.filter { !it.activated }
        val trackedA = tracked.filter { it.activated }
        val pool = joint(trackedA, lost)
        for (t in pool) {   // STrack.multi_predict
            val m = t.mean!!.copyOf()
            if (t.state != State.Tracked) m[7] = 0.0
            val (nm, nc) = Kf.predict(m, t.cov!!); t.mean = nm; t.cov = nc
        }
        fun apply(t: STrack, d: STrack) {
            if (t.state == State.Tracked) { t.update(d, frame); activatedL.add(t) } else { t.reActivate(d, frame); refind.add(t) }
        }
        val (m1, uTrack, uDet) = assign(dists(pool, detections, fuse), detections.size, matchThr)
        for ((i, j) in m1) apply(pool[i], detections[j])

        val rTracked = uTrack.map { pool[it] }.filter { it.state == State.Tracked }
        var uT2: List<Int> = rTracked.indices.toList()
        if (rTracked.isNotEmpty() && second.isNotEmpty()) {
            val (m2, u2, _) = assign(dists(rTracked, second, false), second.size, 0.5)
            for ((i, j) in m2) apply(rTracked[i], second[j])
            uT2 = u2
        }
        for (i in uT2) { val t = rTracked[i]; if (t.state != State.Lost) { t.state = State.Lost; lostL.add(t) } }

        val dets2 = uDet.map { detections[it] }
        var uDet2: List<Int> = dets2.indices.toList()
        if (unconfirmed.isNotEmpty()) {
            val (m3, uUnc, ud) = assign(dists(unconfirmed, dets2, fuse), dets2.size, 0.7)
            for ((i, j) in m3) { unconfirmed[i].update(dets2[j], frame); activatedL.add(unconfirmed[i]) }
            for (i in uUnc) { unconfirmed[i].state = State.Removed; removedL.add(unconfirmed[i]) }
            uDet2 = ud
        }
        for (i in uDet2) { val t = dets2[i]; if (t.score < newThr) continue; t.activate(frame); activatedL.add(t) }
        for (t in lost) if (frame - t.frameId > maxLost) { t.state = State.Removed; removedL.add(t) }

        // trackers/utils/stracks.merge_track_pools (same order: removed history extended last)
        tracked = joint(joint(tracked.filter { it.state == State.Tracked }, activatedL), refind).toMutableList()
        lost = sub(lost, tracked).toMutableList()
        lost.addAll(lostL)
        lost = sub(lost, removed).toMutableList()
        val (a, b) = dedup(tracked, lost); tracked = a.toMutableList(); lost = b.toMutableList()
        removed.addAll(removedL)
        if (removed.size > 1000) removed = removed.takeLast(1000).toMutableList()
        return tracked.filter { it.activated }
    }

    private fun joint(a: List<STrack>, b: List<STrack>): List<STrack> {
        val seen = HashSet<Int>(); val out = ArrayList<STrack>()
        for (t in a) { seen.add(t.trackId); out.add(t) }
        for (t in b) if (seen.add(t.trackId)) out.add(t)
        return out
    }
    private fun sub(a: List<STrack>, b: List<STrack>): List<STrack> { val ids = b.map { it.trackId }.toSet(); return a.filter { it.trackId !in ids } }
    private fun dedup(a: List<STrack>, b: List<STrack>): Pair<List<STrack>, List<STrack>> {
        val d = dists(a, b, false); val da = HashSet<Int>(); val db = HashSet<Int>()
        for (p in a.indices) for (q in b.indices) if (d[p][q] < 0.15) {
            if (a[p].frameId - a[p].startFrame > b[q].frameId - b[q].startFrame) db.add(q) else da.add(p)
        }
        return a.filterIndexed { i, _ -> i !in da } to b.filterIndexed { i, _ -> i !in db }
    }

    private fun dists(a: List<STrack>, b: List<STrack>, fuseScore: Boolean): Array<DoubleArray> {
        val ab = a.map { it.xyxy() }; val bb = b.map { it.xyxy() }
        return Array(a.size) { i -> DoubleArray(b.size) { j ->
            val c = 1.0 - YoloD1.iou(ab[i], bb[j])
            if (fuseScore) 1.0 - (1.0 - c) * b[j].score else c
        } }
    }

    /** lap.lapjv(cost, extend_cost=True, cost_limit=thr): extended (n+m)^2 matrix, off-blocks thr/2, bottom-right 0. */
    private fun assign(c: Array<DoubleArray>, m: Int, thr: Double): Triple<List<Pair<Int, Int>>, List<Int>, List<Int>> {
        val n = c.size   // m passed in: with 0 tracks the matrix has no row to read the detection count from
        if (n == 0 || m == 0) return Triple(emptyList(), (0 until n).toList(), (0 until m).toList())
        val N = n + m
        val e = Array(N) { i -> DoubleArray(N) { j ->
            when {
                i < n && j < m -> c[i][j]
                i >= n && j >= m -> 0.0
                else -> thr / 2
            }
        } }
        val rowTo = hungarian(e)
        val matches = ArrayList<Pair<Int, Int>>(); val ur = ArrayList<Int>(); val usedCol = BooleanArray(m)
        for (i in 0 until n) { val j = rowTo[i]; if (j < m) { matches.add(i to j); usedCol[j] = true } else ur.add(i) }
        return Triple(matches, ur, (0 until m).filter { !usedCol[it] })
    }

    /** O(N^3) Hungarian (Kuhn-Munkres with potentials), returns column of each row. */
    private fun hungarian(a: Array<DoubleArray>): IntArray {
        val n = a.size; val INF = Double.MAX_VALUE / 4
        val u = DoubleArray(n + 1); val v = DoubleArray(n + 1); val p = IntArray(n + 1); val way = IntArray(n + 1)
        for (i in 1..n) {
            p[0] = i; var j0 = 0
            val minv = DoubleArray(n + 1) { INF }; val used = BooleanArray(n + 1)
            do {
                used[j0] = true; val i0 = p[j0]; var delta = INF; var j1 = 0
                for (j in 1..n) if (!used[j]) {
                    val cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0 }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j }
                }
                for (j in 0..n) if (used[j]) { u[p[j]] += delta; v[j] -= delta } else minv[j] -= delta
                j0 = j1
            } while (p[j0] != 0)
            do { val j1 = way[j0]; p[j0] = p[j1]; j0 = j1 } while (j0 != 0)
        }
        val ans = IntArray(n)
        for (j in 1..n) if (p[j] != 0) ans[p[j] - 1] = j - 1
        return ans
    }

    companion object {
        fun xyah(t: DoubleArray) = doubleArrayOf(t[0] + t[2] / 2, t[1] + t[3] / 2, t[2] / t[3], t[3])
    }
}

/** KalmanFilterXYAH of ultralytics (constant velocity, dt = 1, std weights 1/20 and 1/160). */
object Kf {
    private const val WP = 1.0 / 20; private const val WV = 1.0 / 160

    fun initiate(z: DoubleArray): Pair<DoubleArray, Array<DoubleArray>> {
        val h = z[3]
        val std = doubleArrayOf(2 * WP * h, 2 * WP * h, 1e-2, 2 * WP * h, 10 * WV * h, 10 * WV * h, 1e-5, 10 * WV * h)
        return doubleArrayOf(z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0, 0.0) to Array(8) { i -> DoubleArray(8) { j -> if (i == j) std[i] * std[i] else 0.0 } }
    }

    fun predict(m: DoubleArray, P: Array<DoubleArray>): Pair<DoubleArray, Array<DoubleArray>> {
        val h = m[3]
        val std = doubleArrayOf(WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h)
        val nm = DoubleArray(8) { if (it < 4) m[it] + m[it + 4] else m[it] }
        // F P F^T with F = [[I, I], [0, I]]
        val FP = Array(8) { i -> DoubleArray(8) { j -> if (i < 4) P[i][j] + P[i + 4][j] else P[i][j] } }
        val np = Array(8) { i -> DoubleArray(8) { j -> (if (j < 4) FP[i][j] + FP[i][j + 4] else FP[i][j]) + if (i == j) std[i] * std[i] else 0.0 } }
        return nm to np
    }

    fun update(m: DoubleArray, P: Array<DoubleArray>, z: DoubleArray): Pair<DoubleArray, Array<DoubleArray>> {
        val h = m[3]
        val std = doubleArrayOf(WP * h, WP * h, 1e-1, WP * h)
        val S = Array(4) { i -> DoubleArray(4) { j -> P[i][j] + if (i == j) std[i] * std[i] else 0.0 } }
        val Si = inv4(S)
        // K = P H^T S^-1  (8x4), H^T picks the first 4 columns of P
        val K = Array(8) { i -> DoubleArray(4) { j -> (0 until 4).sumOf { k -> P[i][k] * Si[k][j] } } }
        val y = DoubleArray(4) { z[it] - m[it] }
        val nm = DoubleArray(8) { i -> m[i] + (0 until 4).sumOf { k -> K[i][k] * y[k] } }
        // P - K S K^T
        val KS = Array(8) { i -> DoubleArray(4) { j -> (0 until 4).sumOf { k -> K[i][k] * S[k][j] } } }
        val np = Array(8) { i -> DoubleArray(8) { j -> P[i][j] - (0 until 4).sumOf { k -> KS[i][k] * K[j][k] } } }
        return nm to np
    }

    private fun inv4(a: Array<DoubleArray>): Array<DoubleArray> {   // Gauss-Jordan, S is SPD
        val n = 4; val m = Array(n) { i -> DoubleArray(2 * n) { j -> if (j < n) a[i][j] else if (j - n == i) 1.0 else 0.0 } }
        for (c in 0 until n) {
            var piv = c; for (r in c + 1 until n) if (kotlin.math.abs(m[r][c]) > kotlin.math.abs(m[piv][c])) piv = r
            val tmp = m[c]; m[c] = m[piv]; m[piv] = tmp
            val d = m[c][c]; for (j in 0 until 2 * n) m[c][j] /= d
            for (r in 0 until n) if (r != c) { val f = m[r][c]; for (j in 0 until 2 * n) m[r][j] -= f * m[c][j] }
        }
        return Array(n) { i -> DoubleArray(n) { j -> m[i][j + n] } }
    }

    @Suppress("unused") private fun clamp(x: Double, a: Double, b: Double) = max(a, min(b, x))
}
