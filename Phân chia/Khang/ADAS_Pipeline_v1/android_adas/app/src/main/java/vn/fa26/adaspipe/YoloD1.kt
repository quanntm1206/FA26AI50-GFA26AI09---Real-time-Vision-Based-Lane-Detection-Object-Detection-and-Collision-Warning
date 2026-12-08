package vn.fa26.adaspipe

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import com.fa26ai71.adas.inference.InferenceSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class Det(val box: DoubleArray, val score: Double, val cls: Int)

/** Runs the detector graph: NCHW (ONNX) or NHWC (LiteRT/onnx2tf) float input -> (4+nc) x N output, channel-major. */
interface DetBackend : AutoCloseable {
    val inputHW: IntArray?
    val nhwc: Boolean
    fun infer(input: FloatArray, h: Int, w: Int): FloatArray
}

class OrtDetBackend(private val session: InferenceSession) : DetBackend {
    override val inputHW = session.inputShape?.let { s -> intArrayOf(s[2].toInt(), s[3].toInt()).takeIf { it.all { v -> v > 0 } } }
    override val nhwc = false
    override fun infer(input: FloatArray, h: Int, w: Int): FloatArray {
        val env = OrtEnvironment.getEnvironment()
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, h.toLong(), w.toLong())).use { t ->
            session.run(mapOf(session.inputNames.first() to t)).use { res ->
                val b = (res.get(0) as OnnxTensor).floatBuffer
                FloatArray(b.remaining()).also { b.get(it) }
            }
        }
    }
    override fun close() = session.close()
}

/**
 * D1 (YOLOv8s ft 960 + RFS) from a static-shape ONNX export without NMS: `d1_rfs_960.onnx` (1x3x960x960) or a
 * rectangular one such as `d1_960x544.onnx` (1x3x544x960, E4); the input HxW is read from the model.
 * Pre/post-processing follows ultralytics predict for a static-shape ONNX model: LetterBox(auto=False) to HxW with
 * grey 114 padding, RGB / 255; non_max_suppression(conf, iou, multi_label=False, agnostic=False, max_det=300);
 * boxes scaled back to frame pixels and clipped.
 */
class YoloD1(private val backend: DetBackend, private val cfg: PipeConfig) {
    constructor(session: InferenceSession, cfg: PipeConfig) : this(OrtDetBackend(session), cfg)
    private val SH = backend.inputHW?.get(0) ?: cfg.imgsz
    private val SW = backend.inputHW?.get(1) ?: cfg.imgsz
    private val input = FloatArray(3 * SH * SW)
    private val nhwc = backend.nhwc
    val inputHW get() = intArrayOf(SH, SW)
    var lastInferMs = 0.0
        private set

    fun run(argb: IntArray, W: Int, H: Int): List<Det> {
        val r = min(SH.toDouble() / H, SW.toDouble() / W)
        val nw = (W * r).roundToInt(); val nh = (H * r).roundToInt()
        val dw = (SW - nw) / 2.0; val dh = (SH - nh) / 2.0
        val left = (dw - 0.1).roundToInt(); val top = (dh - 0.1).roundToInt()
        letterbox(argb, W, H, nw, nh, left, top)
        val t0 = System.nanoTime()
        val out = backend.infer(input, SH, SW)
        lastInferMs = (System.nanoTime() - t0) / 1e6
        val nc = cfg.names.size
        val n = out.size / (4 + nc)
        val cands = ArrayList<Det>()
        for (i in 0 until n) {
            var best = -1; var bs = 0f
            for (c in 0 until nc) { val s = out[(4 + c) * n + i]; if (s > bs) { bs = s; best = c } }
            if (bs <= cfg.conf) continue
            val cx = out[i].toDouble(); val cy = out[n + i].toDouble(); val w = out[2 * n + i].toDouble(); val h = out[3 * n + i].toDouble()
            val x1 = ((cx - w / 2) - left) / r; val y1 = ((cy - h / 2) - top) / r
            val x2 = ((cx + w / 2) - left) / r; val y2 = ((cy + h / 2) - top) / r
            cands.add(Det(doubleArrayOf(x1, y1, x2, y2), bs.toDouble(), best))
        }
        return nms(cands, W, H)
    }

    /** Bilinear resize (cv2.INTER_LINEAR, half-pixel centres) into the padded HxW RGB plane. */
    private fun letterbox(argb: IntArray, W: Int, H: Int, nw: Int, nh: Int, left: Int, top: Int) {
        val plane = SH * SW
        java.util.Arrays.fill(input, 114f / 255f)
        val sx = W.toDouble() / nw; val sy = H.toDouble() / nh
        for (y in 0 until nh) {
            val fy = max(0.0, (y + 0.5) * sy - 0.5); val y0 = min(fy.toInt(), H - 1); val y1 = min(y0 + 1, H - 1); val wy = fy - y0
            for (x in 0 until nw) {
                val fx = max(0.0, (x + 0.5) * sx - 0.5); val x0 = min(fx.toInt(), W - 1); val x1 = min(x0 + 1, W - 1); val wx = fx - x0
                val p00 = argb[y0 * W + x0]; val p01 = argb[y0 * W + x1]; val p10 = argb[y1 * W + x0]; val p11 = argb[y1 * W + x1]
                val o = (y + top) * SW + (x + left)
                for (ch in 0 until 3) {
                    val sh = 16 - 8 * ch   // R, G, B
                    val v = ((p00 shr sh) and 0xff) * (1 - wx) * (1 - wy) + ((p01 shr sh) and 0xff) * wx * (1 - wy) +
                        ((p10 shr sh) and 0xff) * (1 - wx) * wy + ((p11 shr sh) and 0xff) * wx * wy
                    input[if (nhwc) o * 3 + ch else ch * plane + o] = (v.roundToInt() / 255.0).toFloat()
                }
            }
        }
    }

    private fun nms(c: List<Det>, W: Int, H: Int): List<Det> {
        val sorted = c.sortedByDescending { it.score }.take(30000)
        val keep = ArrayList<Det>()
        val dead = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (dead[i]) continue
            keep.add(sorted[i]); if (keep.size >= 300) break
            for (j in i + 1 until sorted.size) if (!dead[j] && sorted[j].cls == sorted[i].cls && iou(sorted[i].box, sorted[j].box) > cfg.nmsIou) dead[j] = true
        }
        return keep.map { d ->
            val b = d.box
            Det(doubleArrayOf(b[0].coerceIn(0.0, W.toDouble()), b[1].coerceIn(0.0, H.toDouble()), b[2].coerceIn(0.0, W.toDouble()), b[3].coerceIn(0.0, H.toDouble())), d.score, d.cls)
        }
    }

    companion object {
        fun iou(a: DoubleArray, b: DoubleArray): Double {
            val iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); val ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            val inter = iw * ih
            val u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return if (u <= 0) 0.0 else inter / u
        }
    }
}
