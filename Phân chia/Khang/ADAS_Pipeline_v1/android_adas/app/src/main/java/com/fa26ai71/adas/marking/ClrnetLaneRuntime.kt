package com.fa26ai71.adas.marking

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import android.graphics.Rect
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.teach.Pt
import java.nio.FloatBuffer

/**
 * CLRNet-R18 (CULane, clrnet_bestval_20260928_r4 ONNX) on the phone. The CULane-aspect [crop] of the upright frame plays
 * the 1640x590 CULane image; the network sees its lower 320/590 (cut 270) resized to 800x320, BGR / 255 (no mean/std),
 * exactly as scripts/export_quan_lane_onnx.py preprocessing. Lanes come back in frame pixels.
 */
class ClrnetLaneRuntime(
    private val session: InferenceSession?,
    /** E4: replaces the ORT call (NCHW BGR/255 input -> flat predictions), e.g. the LiteRT GPU backbone + ORT head split. */
    private val infer: ((FloatArray) -> FloatArray)? = null,
) {
    var lastInferMs = 0.0
        private set

    fun run(bitmap: Bitmap, crop: Rect): List<List<Pt>> {
        val ch = crop.height()
        val c0 = crop.top + Math.round(ClrnetDecoder.CUT * ch / ClrnetDecoder.ORI_H).toInt()
        val part = Bitmap.createBitmap(bitmap, crop.left, c0, crop.width(), crop.bottom - c0)
        val scaled = Bitmap.createScaledBitmap(part, ClrnetDecoder.IMG_W, ClrnetDecoder.IMG_H, true)
        val W = ClrnetDecoder.IMG_W; val H = ClrnetDecoder.IMG_H
        val px = IntArray(W * H)
        scaled.getPixels(px, 0, W, 0, 0, W, H)
        if (scaled !== part) scaled.recycle()
        part.recycle()
        val plane = W * H
        val x = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = px[i]
            x[i] = (p and 0xff) / 255f                       // B
            x[plane + i] = ((p shr 8) and 0xff) / 255f       // G
            x[2 * plane + i] = ((p shr 16) and 0xff) / 255f  // R
        }
        val t0 = System.nanoTime()
        val pred = infer?.invoke(x) ?: OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), FloatBuffer.wrap(x),
            longArrayOf(1, 3, H.toLong(), W.toLong())).use { t ->
            session!!.run(mapOf("images" to t)).use { r ->
                val buf = (r.get(0) as OnnxTensor).floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }
        lastInferMs = (System.nanoTime() - t0) / 1e6
        return ClrnetDecoder.decode(pred).map { lane ->
            lane.map { (u, v) -> Pt(crop.left + u * crop.width() / ClrnetDecoder.ORI_W, crop.top + v * ch / ClrnetDecoder.ORI_H) }
        }
    }
}
