package vn.fa26.adaspipe

import android.graphics.Rect
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.marking.MarkingCore
import com.fa26ai71.adas.marking.MarkingFrame
import com.fa26ai71.adas.marking.MarkingRuntime
import com.fa26ai71.adas.marking.Polyline
import com.fa26ai71.adas.teach.Pt
import java.util.ArrayDeque
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

class Obj(
    val trackId: Int, var cls: String, val conf: Double, val box: DoubleArray,
    var zM: Double = 0.0, var ttcS: Double? = null, var level: Int = 0, var inPath: Boolean = false, var lateralM: Double = 0.0,
)

class FrameResult(
    val frame: Int, val videoMs: Long, val objects: List<Obj>, val lanes: List<List<Pt>>, val egoIdx: Pair<Int, Int>,
    val marking: Pair<String?, String?>, val fcwLevel: Int, val egoSpeed: Double?, val thwS: Double?, val muted: Boolean,
    val ms: Map<String, Double>,
)

/**
 * Same frame logic as the Python `adas.pipeline.Pipeline` (corridor.mode fixed, fcw.policy all_in_path):
 * lane branch || object branch, then Z = f_y * H_eff / h, scale-change TTC over `window` frames, fixed corridor
 * |X| <= half_width_m (X from h_lateral), FCW = max level in corridor, optional GPS low-speed gate and THW of the closest
 * in-corridor object.
 * Lane branch = the team app's CLRNet runtime + C16 marking runtime (every `marking_every` frames, voter carries over).
 * The Python LaneEventEngine (lane change / solid-line violation events) is NOT ported.
 */
class Pipeline(
    private val cfg: PipeConfig, private val det: YoloD1, private val tracker: ByteTrack,
    private val clrnet: ClrnetLaneRuntime?, private val marking: MarkingRuntime?, parallel: Boolean,
    private val laneEvery: Int = 1,           // live / phone-fast: CLRNet only every k-th processed frame, lanes reused between
    private val useVideoTime: Boolean = false, // live: frames arrive at a variable rate -> TTC slope over real video time
) {
    private val pool = if (parallel && clrnet != null) Executors.newFixedThreadPool(1) else null
    private val hist = HashMap<Int, ArrayDeque<Triple<Int, Double, Double>>>()   // track -> (frame, t_s, h_px)
    private var lastLane: LaneOut? = null
    private var frame = 0
    private var nLane = 0
    private var lastMark: MarkingFrame? = null

    fun process(argb: IntArray, bmp: android.graphics.Bitmap, videoMs: Long, egoV: Double?): FrameResult {
        val W = cfg.frameW; val H = cfg.frameH
        val t0 = System.nanoTime()
        val runLane = clrnet != null && (lastLane == null || frame % laneEvery == 0)
        val laneTask = if (runLane) Callable { laneStep(argb, bmp, W, H) } else null
        val fut = if (pool != null && laneTask != null) pool.submit(laneTask) else null
        val td = System.nanoTime()
        val objs = detectTrack(argb, W, H)
        val msDet = (System.nanoTime() - td) / 1e6
        val tl = System.nanoTime()
        val lane = fut?.get() ?: laneTask?.call() ?: lastLane?.let { LaneOut(it.lanes, it.ego, it.marking, 0.0, 0.0) }
            ?: LaneOut(emptyList(), -1 to -1, null to null, 0.0, 0.0)
        if (runLane) lastLane = lane
        val msLaneWait = (System.nanoTime() - tl) / 1e6
        val t1 = System.nanoTime()
        rangeTtc(objs, videoMs / 1000.0)
        for (o in objs) {
            val u = 0.5 * (o.box[0] + o.box[2])
            val zLat = cfg.fy * cfg.hLateral.getValue(o.cls) / max(o.box[3] - o.box[1], 1.0)
            o.lateralM = (u - cfg.cx) * zLat / cfg.fx
            o.inPath = abs(o.lateralM) <= cfg.halfWidthM
        }
        var fcw = objs.filter { it.inPath }.maxOfOrNull { it.level } ?: 0
        var thw: Double? = null; var muted = false
        if (egoV != null) {
            val lead = objs.filter { it.inPath }.minByOrNull { it.zM }
            if (lead != null && egoV >= cfg.thwMinSpeed) thw = lead.zM / egoV
            if (egoV * 3.6 < cfg.speedGateKmh && fcw > 0) { muted = true; fcw = 0 }
        }
        val t2 = System.nanoTime()
        frame++
        return FrameResult(frame - 1, videoMs, objs, lane.lanes, lane.ego, lane.marking, fcw, egoV, thw, muted,
            mapOf("detect_track" to msDet, "det_infer" to det.lastInferMs, "lane" to lane.ms, "lane_infer" to lane.inferMs,
                "lane_wait" to msLaneWait, "fusion" to (t2 - t1) / 1e6, "e2e" to (t2 - t0) / 1e6))
    }

    private class LaneOut(val lanes: List<List<Pt>>, val ego: Pair<Int, Int>, val marking: Pair<String?, String?>, val ms: Double, val inferMs: Double)

    private fun laneStep(argb: IntArray, bmp: android.graphics.Bitmap, W: Int, H: Int): LaneOut {
        val t = System.nanoTime()
        // phone_lane.crop_params: CULane-aspect crop, top = 0.17 H clamped
        val ch = min(H, (W / (1640.0 / 590.0)).toInt())
        val top = max(0, min((0.17 * H).toInt(), H - ch))
        val lanes = clrnet!!.run(bmp, Rect(0, top, W, top + ch)).filter { it.size >= 2 }
        nLane++
        if (marking != null && nLane % cfg.markingEvery == 1 && lanes.isNotEmpty()) lastMark = marking.process(argb, W, H, lanes)
        val polys = lanes.map { l -> Polyline(DoubleArray(l.size) { l[it].x }, DoubleArray(l.size) { l[it].y }) }
        val geo = if (lanes.isNotEmpty()) MarkingCore.egoGeometry(polys, W, H) else null
        val mk = lastMark
        return LaneOut(lanes, if (geo != null) geo.left to geo.right else -1 to -1,
            (mk?.left?.voted?.type) to (mk?.right?.voted?.type), (System.nanoTime() - t) / 1e6, clrnet.lastInferMs)
    }

    private fun detectTrack(argb: IntArray, W: Int, H: Int): List<Obj> {
        val dets = det.run(argb, W, H)
        val tracks = tracker.update(dets)
        var out = tracks.mapNotNull { t ->
            val name = cfg.names[t.cls]
            if (name !in cfg.keep) null else Obj(t.trackId, name, t.score, t.xyxy())
        }
        if (cfg.vnRemap) out = vnRemap(out)
        return out
    }

    /** adas.detect.vn_remap: pedestrian >= 50 % inside a two-wheeler -> rider; bicycle with height >= 40 px -> motorcycle. */
    private fun vnRemap(objs: List<Obj>): List<Obj> {
        val two = objs.filter { it.cls == "motorcycle" || it.cls == "bicycle" }.map { it.box }
        for (o in objs) {
            if (o.cls == "pedestrian" && two.any { containment(o.box, it) >= 0.5 }) o.cls = "rider"
            else if (o.cls == "bicycle" && o.box[3] - o.box[1] >= 40.0) o.cls = "motorcycle"
        }
        return objs
    }

    private fun containment(a: DoubleArray, b: DoubleArray): Double {
        val ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); val iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    }

    /** adas.range_ttc.RangeTTC.update with dtt.ttc z_from_box / ttc_from_scale / warning_level. */
    private fun rangeTtc(objs: List<Obj>, tS: Double) {
        val w = cfg.window; val dt = 1.0 / cfg.fpsOut
        for (o in objs) {
            val h = max(o.box[3] - o.box[1], 1.0)
            val dq = hist.getOrPut(o.trackId) { ArrayDeque() }
            dq.addLast(Triple(frame, tS, h)); while (dq.size > w) dq.removeFirst()
            o.zM = cfg.fy * cfg.hEff.getValue(o.cls) / h
            var ttc: Double? = null
            if (dq.size == w && dq.last.first - dq.first.first == w - 1) {
                val ys = dq.map { ln(it.third) }
                val ts = if (useVideoTime) dq.map { it.second - dq.first.second } else List(w) { it * dt }
                val tm = (ts.last() - ts.first()) / 2; val ym = ys.average(); val tmean = ts.average()
                var num = 0.0; var den = 0.0
                for (k in 0 until w) { val tc = ts[k] - tmean; num += tc * (ys[k] - ym); den += tc * tc }
                val s = num / den
                if (s * o.zM > cfg.minClosing) ttc = max(1.0 / s - tm, 0.0)
            }
            o.ttcS = ttc
            o.level = when { ttc == null -> 0; ttc <= cfg.criticalS -> 2; ttc <= cfg.warnS -> 1; else -> 0 }
        }
        val alive = objs.map { it.trackId }.toSet()
        hist.keys.filter { it !in alive && hist.getValue(it).last.first < frame - w }.forEach { hist.remove(it) }
    }

    fun close() { pool?.shutdown() }
}
