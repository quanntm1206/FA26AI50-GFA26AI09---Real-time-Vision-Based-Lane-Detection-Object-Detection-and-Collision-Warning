package com.fa26ai71.adas.inference

import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

/** Interface of the team app (inference/OnnxModelSession.kt); here sessions open from a file pushed by adb. */
interface InferenceSession : AutoCloseable {
    val modelId: String
    val inputNames: Set<String>
    val outputNames: Set<String>
    /** Static shape of the first input (e.g. 1,3,544,960), null when unknown. */
    val inputShape: LongArray? get() = null

    fun run(inputs: Map<String, OnnxTensorLike>): OrtSession.Result
}

class OrtFileSession(override val modelId: String, path: String, ep: String, threads: Int) : InferenceSession {
    private val session: OrtSession
    init {
        val env = OrtEnvironment.getEnvironment()
        session = OrtSession.SessionOptions().use { o ->
            o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (threads > 0) o.setIntraOpNumThreads(threads)
            if (ep == "xnnpack") o.addXnnpack(mapOf("intra_op_num_threads" to (if (threads > 0) threads else 4).toString()))
            env.createSession(path, o)
        }
    }
    override val inputNames: Set<String> get() = session.inputNames
    override val outputNames: Set<String> get() = session.outputNames
    override val inputShape: LongArray?
        get() = (session.inputInfo.values.first().info as? ai.onnxruntime.TensorInfo)?.shape
    override fun run(inputs: Map<String, OnnxTensorLike>): OrtSession.Result = session.run(inputs)
    override fun close() = session.close()
}
