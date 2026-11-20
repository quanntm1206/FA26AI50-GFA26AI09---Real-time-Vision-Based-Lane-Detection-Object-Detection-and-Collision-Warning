package com.fa26ai71.adas.proto

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Rect
import android.system.Os
import android.util.Log
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.Cv2BilinearResize
import com.fa26ai71.adas.marking.LaneRuntime
import com.fa26ai71.adas.marking.UfldV2Decoder
import com.fa26ai71.adas.teach.Pt
import java.io.File
import java.nio.FloatBuffer

/**
 * Row-anchor lane student as a QNN QDQ ONNX (scripts/phone/export_student_qdq.py, u16 activations, u8 per-channel weights) on the
 * Hexagon HTP through onnxruntime's QNN execution provider (adastest flavor: onnxruntime-android-qnn; app_fps_protocol_v1
 * amendment 1c). CPU EP fallback is disabled, so a graph the HTP cannot take fails at session creation; the runtime then opens the
 * same file on the ORT CPU EP and reports backend "ort_cpu_fallback" (a deviation, never silent). Same crop / BGR/255 / decode as
 * UfldV2GpuLaneRuntime, but cv2-style bilinear resize (Cv2BilinearResize) and NCHW input. Opened lazily on the lane thread.
 */
class QnnLaneRuntime(
    private val model: File,
    private val inputW: Int,
    private val inputH: Int,
    private val grid: Int,
    private val nativeLibDir: String,
) : LaneRuntime, AutoCloseable {
    override var lastInferMs = 0.0
        private set
    override var lastPreMs = 0.0
        private set
    override var lastDecodeMs = 0.0
        private set
    var backend = "none"
        private set
    var openError: String? = null
        private set

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private lateinit var inName: String
    private var src = IntArray(0)
    private var nchw = FloatArray(0)

    companion object {
        /** FastRPC finds the HTP skel libraries through ADSP_LIBRARY_PATH; must be set before the QNN backend loads. */
        fun adspLibraryPath(nativeLibDir: String) =
            "$nativeLibDir;/vendor/lib64/rfs/dsp/snap;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"

        /** QNN EP provider options (spike 7 settings). */
        val QNN_OPTIONS = mapOf("backend_type" to "htp", "htp_performance_mode" to "burst", "htp_graph_finalization_optimization_mode" to "3")

        /** amendment 12 H1 (extra htp_perf): performance mode of the next session opened; set before the lane runtime opens. */
        @Volatile var perfMode: String = "burst"

        /** [QNN_OPTIONS] with htp_performance_mode = [mode] (burst = [QNN_OPTIONS] unchanged). */
        fun qnnOptions(mode: String): Map<String, String> = QNN_OPTIONS + ("htp_performance_mode" to mode)
    }

    /** htp_performance_mode the session was opened with (amendment 12 H1). */
    var perfModeUsed = "none"
        private set

    @Synchronized
    private fun open(): OrtSession {
        session?.let { return it }
        // SessionOptions hold native memory: closed once the session is created (review 2026-11-12)
        val s = try {
            Os.setenv("ADSP_LIBRARY_PATH", adspLibraryPath(nativeLibDir), true)
            OrtSession.SessionOptions().use { so ->
                so.addConfigEntry("session.disable_cpu_ep_fallback", "1")
                val mode = perfMode
                so.addQnn(qnnOptions(mode))
                env.createSession(model.absolutePath, so).also { backend = "htp"; perfModeUsed = mode }
            }
        } catch (t: Throwable) {
            openError = "${t.javaClass.simpleName}: ${t.message}"
            Log.w("AdasProto", "QNN HTP lane unavailable, ORT CPU fallback: $openError")
            OrtSession.SessionOptions().use { so ->
                so.setIntraOpNumThreads(4)
                env.createSession(model.absolutePath, so).also { backend = "ort_cpu_fallback" }
            }
        }
        inName = s.inputNames.first()
        session = s
        return s
    }

    override fun run(bitmap: Bitmap, crop: Rect, resizeMode: BenchResizeMode): List<List<Pt>> {
        val sess = open()
        val tPre = System.nanoTime()
        val ch = crop.height()
        val c0 = crop.top + Math.round(UfldV2Decoder.CUT * ch / UfldV2Decoder.ORI_H).toInt()
        val n = inputW * inputH
        if (nchw.size != 3 * n) nchw = FloatArray(3 * n)
        // Always the training / PC replica resize (cv2 INTER_LINEAR), whatever [resizeMode]: with the Android Canvas filter the
        // quantized student fell to lane G1 tolerant 0.930 vs 0.953 with this path (amendment 1c), so live == the gated path.
        val sw = crop.width(); val sh = crop.bottom - c0
        if (src.size != sw * sh) src = IntArray(sw * sh)
        bitmap.getPixels(src, 0, sw, crop.left, c0, sw, sh)
        rgbHwcToNchwBgr(Cv2BilinearResize.resizeArgbToRgbFloat(src, sw, sh, inputW, inputH), nchw, n)
        val t0 = System.nanoTime()
        lastPreMs = (t0 - tPre) / 1e6
        val logits = OnnxTensor.createTensor(env, FloatBuffer.wrap(nchw), longArrayOf(1, 3, inputH.toLong(), inputW.toLong())).use { x ->
            sess.run(mapOf(inName to x)).use { r ->
                val fb = (r[0] as OnnxTensor).floatBuffer
                FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val t1 = System.nanoTime()
        lastInferMs = (t1 - t0) / 1e6
        val lanes = UfldV2Decoder.decode(logits, grid = grid).map { ln ->
            ln.map { (u, v) -> Pt(crop.left + u * crop.width() / UfldV2Decoder.ORI_W, crop.top + v * ch / UfldV2Decoder.ORI_H) }
        }
        lastDecodeMs = (System.nanoTime() - t1) / 1e6
        return lanes
    }

    @Synchronized
    override fun close() {
        session?.close(); session = null
    }
}

/** HWC RGB floats in [0,255] (Cv2BilinearResize) -> NCHW planes B, G, R scaled by 1/255, [n] = width * height. */
internal fun rgbHwcToNchwBgr(rgb: FloatArray, out: FloatArray, n: Int) {
    val inv = 1f / 255f
    for (i in 0 until n) {
        out[i] = rgb[i * 3 + 2] * inv
        out[n + i] = rgb[i * 3 + 1] * inv
        out[2 * n + i] = rgb[i * 3] * inv
    }
}
