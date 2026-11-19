package com.fa26ai71.adas.marking

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.teach.Pt
import java.nio.FloatBuffer
import java.util.Locale

/** Per-side result of one frame: frame-level decision, 5-frame vote, and the inputs that produced it. */
data class SideResult(val frame: MarkDecision, val voted: MarkDecision, val c4: C4Decision?, val probs: FloatArray?, val lane: List<Pt>?)

data class MarkingFrame(val yVp: Double?, val h: Double?, val left: SideResult, val right: SideResult, val ms: Double, val reason: String?)

/**
 * Phone runtime of the frozen C16 marking classifier on UFLD lane polylines (full-frame pixels of the upright analysis
 * bitmap). Geometry follows the BDD evaluation (vanishing row + 3.6 m lane width, f = 800 px at 1280 px width).
 * NOTE: the BDD metric (0.946) used labelled polylines; with UFLD polylines on the phone no accuracy has been measured.
 */
class MarkingRuntime(private val session: InferenceSession, private val tau: Double = 0.5) {
    private val voters = mapOf("left" to Voter(), "right" to Voter())

    fun process(argb: IntArray, W: Int, H: Int, lanes: List<List<Pt>>): MarkingFrame {
        val t0 = System.nanoTime()
        val polys = lanes.filter { it.size >= 2 }.map { l -> Polyline(DoubleArray(l.size) { l[it].x }, DoubleArray(l.size) { l[it].y }) }
        val geo = MarkingCore.egoGeometry(polys, W, H)
        if (geo == null) {
            val miss = MarkDecision(null, null, null, "NO_EGO_GEOMETRY", null)
            val l = SideResult(miss, voters.getValue("left").push(miss), null, null, null)
            val r = SideResult(miss, voters.getValue("right").push(miss), null, null, null)
            return MarkingFrame(null, null, l, r, (System.nanoTime() - t0) / 1e6, "NO_EGO_GEOMETRY")
        }
        val lanesFull = lanes.filter { it.size >= 2 }
        val f = 800.0 * W / 1280.0
        val sides = listOf("left" to geo.left, "right" to geo.right)
        val strips = sides.map { (_, idx) -> MarkingCore.sampleStripArgb(argb, W, H, polys[idx], geo.yVp, geo.h, f) }
        val inputs = strips.map { MarkingCore.normalise(it.gray, it.xMax) }
        val c4s = strips.map { MarkingCore.decideAndPaint(it.gray, it.yellow, it.xMax, C4Params.FROZEN).first }
        val probs = classify(inputs)
        val out = sides.mapIndexed { i, (side, idx) ->
            val d = if (strips[i].xMax.isNaN()) MarkDecision(null, null, null, "NO_STRIP", null) else MarkingCore.frameDecision(probs[i], c4s[i], tau)
            SideResult(d, voters.getValue(side).push(d), c4s[i], probs[i], lanesFull[idx])
        }
        return MarkingFrame(geo.yVp, geo.h, out[0], out[1], (System.nanoTime() - t0) / 1e6, null)
    }

    private fun classify(xs: List<FloatArray>): List<FloatArray> {
        val n = xs.size
        val flat = FloatArray(n * xs[0].size)
        xs.forEachIndexed { i, x -> System.arraycopy(x, 0, flat, i * x.size, x.size) }
        val env = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), longArrayOf(n.toLong(), 2, MarkingConst.ROWS.toLong(), MarkingConst.COLS.toLong())).use { t ->
            session.run(mapOf("strips" to t)).use { r ->
                val buf = (r.get(0) as OnnxTensor).floatBuffer
                val all = FloatArray(buf.remaining()).also { buf.get(it) }
                List(n) { i -> all.copyOfRange(i * 5, i * 5 + 5) }
            }
        }
    }

    companion object {
        const val CSV_HEADER = "elapsed_ns,video_ms,ms,y_vp,h,side,c4_type,c4_mult,c4_color,p_solid1,p_solid2,p_broken1,p_broken2,p_mixed2," +
            "frame_type,frame_mult,frame_color,frame_reason,vote_type,vote_mult,vote_color,vote_reason"

        fun csvRows(nowNs: Long, videoMs: String, m: MarkingFrame): List<String> = listOf("left" to m.left, "right" to m.right).map { (side, s) ->
            fun q(v: Any?) = v?.toString() ?: ""
            val p = s.probs?.joinToString(",") { "%.4f".format(Locale.US, it) } ?: ",,,,"
            listOf(nowNs, videoMs, "%.1f".format(Locale.US, m.ms), m.yVp?.let { "%.1f".format(Locale.US, it) } ?: "", m.h?.let { "%.3f".format(Locale.US, it) } ?: "",
                side, q(s.c4?.type), q(s.c4?.multiplicity), q(s.c4?.color), p, q(s.frame.type), q(s.frame.multiplicity), q(s.frame.color), q(s.frame.reason),
                q(s.voted.type), q(s.voted.multiplicity), q(s.voted.color), q(s.voted.reason)).joinToString(",")
        }

        /** Vietnamese label for the banner. */
        fun label(d: MarkDecision): String {
            val t = when (d.type) { "solid" -> "LIỀN"; "broken" -> "ĐỨT"; "mixed" -> "LIỀN+ĐỨT"; else -> return "?" }
            val m = if (d.multiplicity == "double") " đôi" else ""
            val c = if (d.color == "yellow") " vàng" else " trắng"
            return t + m + c
        }
    }
}
