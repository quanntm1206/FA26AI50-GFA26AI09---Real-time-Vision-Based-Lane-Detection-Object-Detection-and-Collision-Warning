package vn.fa26.adaspipe

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * E4 GPU split of CLRNet (same as adas.lane.SplitClrnet on the PC): backbone + FPN neck as TFLite fp16 on the GPU
 * delegate (falls back to CPU), the ROI-gather head (GridSample / ScatterND, not GPU-delegable) as ONNX on ORT CPU.
 * Head inputs are matched to the TFLite NHWC outputs by (C, h, w) and transposed back to NCHW.
 */
class LiteRtLaneSplit(bnPath: String, headPath: String, gpu: Boolean, headThreads: Int) : AutoCloseable {
    private var delegate: GpuDelegate? = null
    private val interp: Interpreter
    val onGpu: Boolean
    private val head: OrtSession
    init {
        var ip: Interpreter? = null
        if (gpu) {
            try {
                val d = GpuDelegate(GpuDelegate.Options().setPrecisionLossAllowed(true))
                ip = Interpreter(File(bnPath), Interpreter.Options().addDelegate(d))
                delegate = d
            } catch (e: Throwable) { delegate?.close(); delegate = null }
        }
        onGpu = ip != null
        interp = ip ?: Interpreter(File(bnPath))
        head = OrtSession.SessionOptions().use { o ->
            o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (headThreads > 0) o.setIntraOpNumThreads(headThreads)
            OrtEnvironment.getEnvironment().createSession(headPath, o)
        }
    }
    private val inShape = interp.getInputTensor(0).shape()   // 1, 320, 800, 3
    private val outs = (0 until interp.outputTensorCount).map { interp.getOutputTensor(it).shape() }  // 1, h, w, C
    private val inBuf = ByteBuffer.allocateDirect(4 * inShape.reduce(Int::times)).order(ByteOrder.nativeOrder())
    private val outBufs = outs.map { ByteBuffer.allocateDirect(4 * it.reduce(Int::times)).order(ByteOrder.nativeOrder()) }
    /** head input name -> TFLite output index, by (C, h, w) */
    private val map: Map<String, Int> = head.inputInfo.mapValues { (_, v) ->
        val s = (v.info as TensorInfo).shape
        outs.indexOfFirst { it[1].toLong() == s[2] && it[2].toLong() == s[3] && it[3].toLong() == s[1] }
            .also { require(it >= 0) { "no TFLite output for head input ${s.toList()}" } }
    }
    private val nhwc = FloatArray(inShape.reduce(Int::times))
    val shapes get() = "in ${inShape.toList()} out ${outs.map { it.toList() }} gpu $onGpu"

    /** NCHW BGR/255 (1, 3, 320, 800) -> flat CLRNet predictions */
    fun infer(x: FloatArray): FloatArray {
        val h = inShape[1]; val w = inShape[2]; val plane = h * w
        for (i in 0 until plane) { nhwc[3 * i] = x[i]; nhwc[3 * i + 1] = x[plane + i]; nhwc[3 * i + 2] = x[2 * plane + i] }
        inBuf.rewind(); inBuf.asFloatBuffer().put(nhwc)
        val outMap = HashMap<Int, Any>()
        outBufs.forEachIndexed { i, b -> b.rewind(); outMap[i] = b }
        interp.runForMultipleInputsOutputs(arrayOf(inBuf), outMap)
        val env = OrtEnvironment.getEnvironment()
        val feeds = map.mapValues { (_, k) ->
            val (_, fh, fw, c) = outs[k].toList()
            val src = FloatArray(fh * fw * c).also { outBufs[k].rewind(); outBufs[k].asFloatBuffer().get(it) }
            val dst = FloatArray(src.size)
            val p = fh * fw
            for (i in 0 until p) for (ch in 0 until c) dst[ch * p + i] = src[i * c + ch]
            OnnxTensor.createTensor(env, FloatBuffer.wrap(dst), longArrayOf(1, c.toLong(), fh.toLong(), fw.toLong()))
        }
        try {
            head.run(feeds).use { r ->
                val buf = (r.get(0) as OnnxTensor).floatBuffer
                return FloatArray(buf.remaining()).also { buf.get(it) }
            }
        } finally { feeds.values.forEach { it.close() } }
    }

    override fun close() { interp.close(); delegate?.close(); head.close() }
}
