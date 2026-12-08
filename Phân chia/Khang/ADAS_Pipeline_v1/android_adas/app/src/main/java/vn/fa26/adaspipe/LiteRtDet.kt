package vn.fa26.adaspipe

import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * E4 GPU trial: the detector as a TFLite model (onnx2tf conversion of the same ONNX export, NHWC float input) run by
 * the LiteRT Interpreter, on the GPU delegate when [gpu] (falls back to CPU with [threads] when the delegate fails).
 * Output is returned channel-major (4+nc) x N like the ONNX graph, transposing if the model gives N x (4+nc).
 */
class LiteRtDetBackend(path: String, gpu: Boolean, threads: Int, private val nc4: Int) : DetBackend {
    private var delegate: GpuDelegate? = null
    private val interp: Interpreter
    val onGpu: Boolean
    init {
        var ok = false
        var ip: Interpreter? = null
        if (gpu) {
            try {
                val d = GpuDelegate(GpuDelegate.Options().setPrecisionLossAllowed(true))
                ip = Interpreter(File(path), Interpreter.Options().addDelegate(d))
                delegate = d; ok = true
            } catch (e: Throwable) { delegate?.close(); delegate = null }
        }
        interp = ip ?: Interpreter(File(path), Interpreter.Options().apply { if (threads > 0) setNumThreads(threads) })
        onGpu = ok
    }
    private val inShape = interp.getInputTensor(0).shape()       // 1, H, W, 3
    private val outShape = interp.getOutputTensor(0).shape()     // 1, 4+nc, N  or  1, N, 4+nc
    override val inputHW = intArrayOf(inShape[1], inShape[2])
    override val nhwc = true
    private val inBuf = ByteBuffer.allocateDirect(4 * inShape.reduce(Int::times)).order(ByteOrder.nativeOrder())
    private val outBuf = ByteBuffer.allocateDirect(4 * outShape.reduce(Int::times)).order(ByteOrder.nativeOrder())
    val shapes get() = "in ${inShape.toList()} out ${outShape.toList()} gpu $onGpu"

    override fun infer(input: FloatArray, h: Int, w: Int): FloatArray {
        inBuf.rewind(); inBuf.asFloatBuffer().put(input)
        outBuf.rewind()
        interp.run(inBuf, outBuf)
        outBuf.rewind()
        val raw = FloatArray(outShape.reduce(Int::times)).also { outBuf.asFloatBuffer().get(it) }
        if (outShape[1] == nc4) return raw
        val n = outShape[1]; val c = outShape[2]
        return FloatArray(raw.size).also { t -> for (i in 0 until n) for (k in 0 until c) t[k * n + i] = raw[i * c + k] }
    }

    override fun close() { interp.close(); delegate?.close() }
}
