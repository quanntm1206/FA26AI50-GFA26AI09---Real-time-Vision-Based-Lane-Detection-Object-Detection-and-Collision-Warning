package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.marking.LaneRuntime
import com.fa26ai71.adas.marking.UfldV2Decoder
import com.fa26ai71.adas.teach.Pt
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Row-anchor lane student (scripts/lane/ufldv2_student.py) as onnx2tf fp16 TFLite, NHWC BGR/255, on the LiteRT GPU
 * delegate; XNNPACK 4 threads when the GPU delegate cannot be created. Same crop geometry and output contract as
 * ClrnetLaneRuntime. The interpreter is created lazily on the first [run], so it lives on the lane thread (the GPU
 * delegate is bound to the thread that created it); call [close] on that thread too.
 */
class UfldV2GpuLaneRuntime(
    private val model: File,
    private val inputW: Int,
    private val inputH: Int,
    private val grid: Int,
    private val gpuCacheDir: File?,
    /** false = GPU computes in fp32 (GpuDelegateFactory.Options.setPrecisionLossAllowed(false)); app_fps_protocol_v1 lane G1. */
    private val precisionLossAllowed: Boolean = true,
) : LaneRuntime, AutoCloseable {
    override var lastInferMs = 0.0
        private set
    override var lastPreMs = 0.0
        private set
    override var lastDecodeMs = 0.0
        private set
    var backend = "none"
        private set

    private var gpu: GpuDelegate? = null
    private var interpreter: Interpreter? = null
    private lateinit var inBuf: ByteBuffer
    private lateinit var outBuf: ByteBuffer
    private lateinit var logits: FloatArray
    private var px = IntArray(0)
    private var nhwc = FloatArray(0)
    private var scaledBuf: Bitmap? = null
    private val filterPaint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)

    private companion object {
        const val INV255 = 1f / 255f
    }

    private fun open(): Interpreter {
        interpreter?.let { return it }
        val it = try {
            val o = GpuDelegateFactory.Options()
                .setPrecisionLossAllowed(precisionLossAllowed)
                .setInferencePreference(GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
            if (gpuCacheDir != null) {
                gpuCacheDir.mkdirs()
                o.setSerializationParams(gpuCacheDir.absolutePath, model.name.substringBefore('.') + if (precisionLossAllowed) "" else "-fp32")
            }
            val g = GpuDelegate(o).also { gpu = it }
            Interpreter(model, Interpreter.Options().addDelegate(g)).also { backend = "gpu" }
        } catch (t: Throwable) {
            Log.w("AdasProto", "UfldV2 GPU delegate unavailable, XNNPACK 4: ${t.message}")
            gpu?.close(); gpu = null
            Interpreter(model, Interpreter.Options().setNumThreads(4).setUseXNNPACK(true)).also { backend = "xnnpack4" }
        }
        inBuf = ByteBuffer.allocateDirect(it.getInputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
        outBuf = ByteBuffer.allocateDirect(it.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
        logits = FloatArray(it.getOutputTensor(0).numElements())
        interpreter = it
        return it
    }

    override fun run(bitmap: Bitmap, crop: Rect, resizeMode: BenchResizeMode): List<List<Pt>> {
        val itp = open()
        val tPre = System.nanoTime()
        val ch = crop.height()
        val c0 = crop.top + Math.round(UfldV2Decoder.CUT * ch / UfldV2Decoder.ORI_H).toInt()
        // crop + bilinear resize in one filtered draw into a reused bitmap (no per-call crop / scaled allocations)
        val dst = scaledBuf?.takeIf { it.width == inputW && it.height == inputH }
            ?: Bitmap.createBitmap(inputW, inputH, Bitmap.Config.ARGB_8888).also { scaledBuf = it }
        android.graphics.Canvas(dst).drawBitmap(bitmap, Rect(crop.left, c0, crop.right, crop.bottom),
            Rect(0, 0, inputW, inputH), filterPaint)
        val n = inputW * inputH
        if (px.size != n) px = IntArray(n)
        if (nhwc.size != 3 * n) nhwc = FloatArray(3 * n)
        dst.getPixels(px, 0, inputW, 0, 0, inputW, inputH)
        val x = nhwc
        var j = 0
        for (i in 0 until n) { // NHWC, BGR / 255
            val p = px[i]
            x[j] = (p and 0xff) * INV255; x[j + 1] = ((p shr 8) and 0xff) * INV255; x[j + 2] = ((p shr 16) and 0xff) * INV255
            j += 3
        }
        inBuf.rewind()
        inBuf.asFloatBuffer().put(x) // one bulk copy into the direct buffer
        inBuf.rewind(); outBuf.rewind()
        val t0 = System.nanoTime()
        lastPreMs = (t0 - tPre) / 1e6
        itp.run(inBuf, outBuf)
        val t1 = System.nanoTime()
        lastInferMs = (t1 - t0) / 1e6
        outBuf.rewind(); outBuf.asFloatBuffer().get(logits)
        val lanes = UfldV2Decoder.decode(logits, grid = grid).map { ln ->
            ln.map { (u, v) -> Pt(crop.left + u * crop.width() / UfldV2Decoder.ORI_W, crop.top + v * ch / UfldV2Decoder.ORI_H) }
        }
        lastDecodeMs = (System.nanoTime() - t1) / 1e6
        return lanes
    }

    override fun close() {
        interpreter?.close(); interpreter = null
        gpu?.close(); gpu = null
    }
}
