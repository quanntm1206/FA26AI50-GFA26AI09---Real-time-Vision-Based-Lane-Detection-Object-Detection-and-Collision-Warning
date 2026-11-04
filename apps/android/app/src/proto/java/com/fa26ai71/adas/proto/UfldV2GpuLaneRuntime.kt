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

    private fun open(): Interpreter {
        interpreter?.let { return it }
        val it = try {
            val o = GpuDelegateFactory.Options()
                .setPrecisionLossAllowed(true)
                .setInferencePreference(GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
            if (gpuCacheDir != null) {
                gpuCacheDir.mkdirs()
                o.setSerializationParams(gpuCacheDir.absolutePath, model.name.substringBefore('.'))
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
        val part = Bitmap.createBitmap(bitmap, crop.left, c0, crop.width(), crop.bottom - c0)
        val scaled = Bitmap.createScaledBitmap(part, inputW, inputH, true)
        val n = inputW * inputH
        if (px.size != n) px = IntArray(n)
        scaled.getPixels(px, 0, inputW, 0, 0, inputW, inputH)
        if (scaled !== part) scaled.recycle()
        part.recycle()
        inBuf.rewind()
        val f = inBuf.asFloatBuffer()
        for (i in 0 until n) { // NHWC, BGR / 255
            val p = px[i]
            f.put((p and 0xff) / 255f); f.put(((p shr 8) and 0xff) / 255f); f.put(((p shr 16) and 0xff) / 255f)
        }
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
