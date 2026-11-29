package com.fa26ai71.adas.proto

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.marking.ClrnetBackend
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * phone_lane_fps_protocol_v1 `clrnet*_split_gpu`: CLRNet cut at the 3 FPN outputs (scripts/phone/clrnet_split.py).
 * Backbone+neck = onnx2tf fp16 TFLite on the LiteRT GPU delegate (NHWC), head = ONNX fp32 on ORT CPU (GridSample /
 * ScatterND stay there). TFLite output i is FPN cut i (checked on the PC, tflite_check.json). Create, use and close on
 * the lane thread only (GPU delegate is bound to its thread).
 */
class SplitClrnetBackend(
    bnTflite: File,
    private val head: InferenceSession,
    private val cutNames: List<String>,
    gpuCacheDir: File?,
) : ClrnetBackend, AutoCloseable {
    private val gpu: GpuDelegate
    private val interpreter: Interpreter
    private val inBuf: ByteBuffer
    private val outBufs: Array<ByteBuffer>
    private val outShapes: List<IntArray>   // NHWC

    init {
        val o = GpuDelegateFactory.Options()
            .setPrecisionLossAllowed(true)
            .setInferencePreference(GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
        if (gpuCacheDir != null) {
            gpuCacheDir.mkdirs()
            o.setSerializationParams(gpuCacheDir.absolutePath, bnTflite.name.substringBefore('.'))
        }
        gpu = GpuDelegate(o)
        interpreter = Interpreter(bnTflite, Interpreter.Options().addDelegate(gpu))
        require(interpreter.outputTensorCount == cutNames.size) { "bn outputs ${interpreter.outputTensorCount} != ${cutNames.size}" }
        inBuf = ByteBuffer.allocateDirect(interpreter.getInputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
        outShapes = (0 until interpreter.outputTensorCount).map { interpreter.getOutputTensor(it).shape() }
        outBufs = Array(outShapes.size) { ByteBuffer.allocateDirect(interpreter.getOutputTensor(it).numBytes()).order(ByteOrder.nativeOrder()) }
    }

    override fun predict(x: FloatArray, w: Int, h: Int): FloatArray {
        val t0 = System.nanoTime()
        val plane = w * h
        inBuf.rewind()
        val fin = inBuf.asFloatBuffer()
        for (i in 0 until plane) {                       // NCHW -> NHWC
            fin.put(x[i]); fin.put(x[plane + i]); fin.put(x[2 * plane + i])
        }
        inBuf.rewind()
        outBufs.forEach { it.rewind() }
        val t1 = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(inBuf), outBufs.indices.associateWith { outBufs[it] as Any })
        val t2 = System.nanoTime()
        val env = OrtEnvironment.getEnvironment()
        val tensors = outShapes.mapIndexed { k, s ->
            val (hh, ww, cc) = Triple(s[1], s[2], s[3])
            val src = outBufs[k].also { it.rewind() }.asFloatBuffer()
            val nchw = FloatArray(cc * hh * ww)
            for (y in 0 until hh) for (xx in 0 until ww) for (c in 0 until cc) {
                nchw[(c * hh + y) * ww + xx] = src.get()
            }
            cutNames[k] to OnnxTensor.createTensor(env, FloatBuffer.wrap(nchw), longArrayOf(1, cc.toLong(), hh.toLong(), ww.toLong()))
        }
        val t3 = System.nanoTime()
        try {
            head.run(tensors.toMap()).use { r ->
                val buf = (r.get(0) as OnnxTensor).floatBuffer
                val out = FloatArray(buf.remaining()).also { buf.get(it) }
                val t4 = System.nanoTime()
                last = Timing((t2 - t1) / 1e6, (t4 - t3) / 1e6, ((t1 - t0) + (t3 - t2)) / 1e6)
                return out
            }
        } finally {
            tensors.forEach { it.second.close() }
        }
    }

    /** Per-call split of the last [predict]: GPU backbone+neck, ORT head, NHWC/NCHW copies (ms). */
    data class Timing(val bnMs: Double, val headMs: Double, val copyMs: Double)

    companion object {
        @Volatile var last: Timing? = null
    }

    override fun close() {
        interpreter.close()
        gpu.close()
        head.close()
    }
}
