package com.fa26ai71.adas.marking

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import android.graphics.Rect
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.Cv2BilinearResize
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.teach.Pt
import java.nio.FloatBuffer

/**
 * CLRNet-R18 (CULane, clrnet_bestval_20260928_r4 ONNX) on the phone. The CULane-aspect [crop] of the upright frame plays
 * the 1640x590 CULane image; the network sees its lower 320/590 (cut 270) resized to 800x320 (or the [inputW]x[inputH] of another export, e.g. E5 640x256), BGR / 255 (no mean/std),
 * exactly as scripts/export_quan_lane_onnx.py preprocessing. Lanes come back in frame pixels.
 */
class ClrnetLaneRuntime private constructor(
    private val session: InferenceSession?,
    private val backend: ClrnetBackend?,
    private val inputW: Int,
    private val inputH: Int,
) : LaneRuntime {
    constructor(
        session: InferenceSession,
        inputW: Int = ClrnetDecoder.IMG_W,
        inputH: Int = ClrnetDecoder.IMG_H,
    ) : this(session, null, inputW, inputH)

    /** Same pre/post-processing, network run by [backend] (e.g. split TFLite GPU + ORT head in the proto flavour). */
    constructor(backend: ClrnetBackend, inputW: Int, inputH: Int) : this(null, backend, inputW, inputH)

    override var lastInferMs = 0.0
        private set
    override var lastPreMs = 0.0
        private set
    override var lastDecodeMs = 0.0
        private set

    // reused per call (one lane thread); values are fully rewritten each run
    private var xBuf = FloatArray(0)
    private var pxBuf = IntArray(0)

    override fun run(
        bitmap: Bitmap,
        crop: Rect,
        resizeMode: BenchResizeMode,
    ): List<List<Pt>> {
        val tPre = System.nanoTime()
        val ch = crop.height()
        val c0 = crop.top + Math.round(ClrnetDecoder.CUT * ch / ClrnetDecoder.ORI_H).toInt()
        val part = Bitmap.createBitmap(bitmap, crop.left, c0, crop.width(), crop.bottom - c0)
        val W = inputW; val H = inputH
        val plane = W * H
        if (xBuf.size != 3 * plane) xBuf = FloatArray(3 * plane)
        val x = xBuf
        when (resizeMode) {
            BenchResizeMode.ANDROID -> {
                val scaled = Bitmap.createScaledBitmap(part, W, H, true)
                if (pxBuf.size != plane) pxBuf = IntArray(plane)
                val px = pxBuf
                scaled.getPixels(px, 0, W, 0, 0, W, H)
                if (scaled !== part) scaled.recycle()
                for (i in 0 until plane) {
                    val p = px[i]
                    x[i] = (p and 0xff) / 255f
                    x[plane + i] = ((p shr 8) and 0xff) / 255f
                    x[2 * plane + i] = ((p shr 16) and 0xff) / 255f
                }
            }
            BenchResizeMode.CV2 -> {
                val src = IntArray(part.width * part.height)
                part.getPixels(src, 0, part.width, 0, 0, part.width, part.height)
                val rgb = Cv2BilinearResize.resizeArgbToRgbFloat(src, part.width, part.height, W, H)
                for (i in 0 until plane) {
                    x[i] = rgb[i * 3 + 2] / 255f
                    x[plane + i] = rgb[i * 3 + 1] / 255f
                    x[2 * plane + i] = rgb[i * 3] / 255f
                }
            }
        }
        part.recycle()
        val t0 = System.nanoTime()
        lastPreMs = (t0 - tPre) / 1e6
        val pred = backend?.predict(x, W, H) ?: runOrt(x, W, H)
        val t1 = System.nanoTime()
        lastInferMs = (t1 - t0) / 1e6
        return ClrnetDecoder.decode(pred, W).map { lane ->
            lane.map { (u, v) -> Pt(crop.left + u * crop.width() / ClrnetDecoder.ORI_W, crop.top + v * ch / ClrnetDecoder.ORI_H) }
        }.also { lastDecodeMs = (System.nanoTime() - t1) / 1e6 }
    }

    private fun runOrt(x: FloatArray, W: Int, H: Int): FloatArray {
        val env = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, H.toLong(), W.toLong())).use { t ->
            session!!.run(mapOf("images" to t)).use { r ->
                val buf = (r.get(0) as OnnxTensor).floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }
    }
}

/** CLRNet network run on a preprocessed NCHW BGR/255 input [x] (1x3x[h]x[w]); returns the flat predictions [1,192,78]. */
fun interface ClrnetBackend {
    fun predict(x: FloatArray, w: Int, h: Int): FloatArray
}
