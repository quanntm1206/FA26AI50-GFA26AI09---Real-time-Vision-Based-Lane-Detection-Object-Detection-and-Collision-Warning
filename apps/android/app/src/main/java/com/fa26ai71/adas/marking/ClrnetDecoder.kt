package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Port of adas_baselines.lane.rv3.clrnet_decode (== official CLRNet-R18 CULane decoder: softmax conf >= 0.4, CUDA lane
 * NMS thr 50 px top-4, predictions_to_pred). Input: ONNX "predictions" [192 x 78] row-major. Output lanes in the
 * 1640x590 CULane frame, bottom -> top, as (x, y) pairs at the 72 prior rows. Checked by ClrnetDecoderTest.
 */
object ClrnetDecoder {
    const val N_OFFSETS = 72
    const val N_STRIPS = N_OFFSETS - 1
    const val IMG_W = 800
    const val IMG_H = 320
    const val CONF = 0.4
    const val NMS_THRES = 50f
    const val MAX_LANES = 4
    const val ORI_W = 1640.0
    const val ORI_H = 590.0
    const val CUT = 270.0
    const val ROW = 78
    private val PRIOR_YS = DoubleArray(N_OFFSETS) { 1.0 - it / (N_OFFSETS - 1.0) }

    private fun close(a: FloatArray, b: FloatArray, thr: Float): Boolean {
        val startA = (a[2] * N_STRIPS + 0.5f).toInt(); val startB = (b[2] * N_STRIPS + 0.5f).toInt()
        val start = max(startA, startB)
        val endA = (startA + a[4] - 1 + 0.5f - (if (a[4] - 1 < 0) 1 else 0)).toInt()
        val endB = (startB + b[4] - 1 + 0.5f - (if (b[4] - 1 < 0) 1 else 0)).toInt()
        val end = min(min(endA, endB), N_OFFSETS - 1)
        if (end < start) return false
        var dist = 0f
        for (i in (5 + start)..(5 + end)) dist += abs(a[i] - b[i])
        return dist < thr * (end - start + 1)
    }

    /** [imgW] = network input width of the exported model (800 deployed, 640 for E5 L-a): NMS works in its pixels. */
    fun decode(pred: FloatArray, imgW: Int = IMG_W): List<List<Pair<Double, Double>>> {
        val n = pred.size / ROW
        data class P(val idx: Int, val score: Float)
        val cands = mutableListOf<P>()
        for (i in 0 until n) {
            val l0 = pred[i * ROW].toDouble(); val l1 = pred[i * ROW + 1].toDouble()
            val m = max(l0, l1)
            val s = (exp(l1 - m) / (exp(l0 - m) + exp(l1 - m))).toFloat()
            if (s >= CONF) cands += P(i, s)
        }
        if (cands.isEmpty()) return emptyList()
        // NMS rows: [c0, c1, start_y, start_x, length*n_strips, offsets*(img_w-1)]
        val rows = cands.associate { c ->
            val o = c.idx * ROW
            val r = FloatArray(5 + N_OFFSETS)
            for (k in 0 until 4) r[k] = pred[o + k]
            r[4] = pred[o + 5] * N_STRIPS
            for (k in 0 until N_OFFSETS) r[5 + k] = pred[o + 6 + k] * (imgW - 1)
            c.idx to r
        }
        val order = cands.sortedByDescending { it.score }                    // stable for equal scores
        val removed = BooleanArray(order.size)
        val keep = mutableListOf<Int>()
        for (ii in order.indices) {
            if (removed[ii]) continue
            keep += order[ii].idx
            if (keep.size == MAX_LANES) break
            for (jj in ii + 1 until order.size) if (!removed[jj] && close(rows.getValue(order[ii].idx), rows.getValue(order[jj].idx), NMS_THRES)) removed[jj] = true
        }
        val lanes = mutableListOf<List<Pair<Double, Double>>>()
        for (idx in keep) {
            val o = idx * ROW
            val xs = DoubleArray(N_OFFSETS) { pred[o + 6 + it].toDouble() }
            val start = min(max(0, Math.rint(pred[o + 2].toDouble() * N_STRIPS).toInt()), N_STRIPS)
            val length = Math.rint(Math.rint(pred[o + 5].toDouble() * N_STRIPS)).toInt()
            val end = min(start + length - 1, N_OFFSETS - 1)
            // head points before 'start' survive only if they and every point up to 'start' are inside [0, 1]
            var run = true
            for (k in start - 1 downTo 0) { run = run && xs[k] >= 0.0 && xs[k] <= 1.0; if (!run) xs[k] = -2.0 }
            for (k in (end + 1) until N_OFFSETS) xs[k] = -2.0
            val pts = mutableListOf<Pair<Double, Double>>()
            for (k in N_OFFSETS - 1 downTo 0) {                       // flip: bottom -> top
                if (xs[k] < 0) continue
                val y = (PRIOR_YS[k] * (ORI_H - CUT) + CUT) / ORI_H
                pts += (xs[k] * ORI_W) to (y * ORI_H)
            }
            if (pts.size > 1) lanes += pts
        }
        return lanes
    }
}
