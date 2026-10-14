package com.fa26ai71.adas.proto

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.util.Log
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import java.io.File
import java.io.FileNotFoundException
import java.security.DigestInputStream
import java.security.MessageDigest

object ProtoOrt {
    private const val TAG = "AdasProto"

    data class OpenMeta(
        val executionProvider: String,
        val intraOpThreads: Int,
    )

    private class OrtInferenceSession(
        override val modelId: String,
        private val session: OrtSession,
    ) : InferenceSession {
        override val inputNames: Set<String> = session.inputNames
        override val outputNames: Set<String> = session.outputNames
        override fun run(inputs: Map<String, ai.onnxruntime.OnnxTensorLike>) = session.run(inputs)
        override fun close() { session.close() }
    }

    /**
     * Opens a CPU/XNNPACK session. Default [intraOpThreads] is 2; SEQUENTIAL mode;
     * XNNPACK EP is attempted when available (try/catch).
     */
    fun openCpu(
        assetManager: AssetManager,
        asset: ModelAsset,
        modelDir: File,
        intraOpThreads: Int = 2,
        metaOut: ((OpenMeta) -> Unit)? = null,
    ): ModelSessionOpenResult {
        val expected = asset.expectedSha256
            ?: return ModelSessionOpenResult.Unavailable("MODEL_HASH_UNPINNED", asset.assetPath)
        val target = File(modelDir, "$expected.onnx")
        if (!target.isFile) {
            val tmp = File(modelDir, "$expected.onnx.part")
            val actual = try {
                modelDir.mkdirs()
                val digest = MessageDigest.getInstance("SHA-256")
                assetManager.open(asset.assetPath).use { input ->
                    DigestInputStream(input, digest).use { din ->
                        tmp.outputStream().use { out -> din.copyTo(out, 1 shl 20) }
                    }
                }
                digest.digest().joinToString("") { "%02x".format(it) }
            } catch (error: FileNotFoundException) {
                return ModelSessionOpenResult.Unavailable("MODEL_ASSET_MISSING", asset.assetPath)
            } catch (error: Exception) {
                tmp.delete()
                return ModelSessionOpenResult.Unavailable("MODEL_ASSET_READ_FAILED", error.message.orEmpty())
            }
            if (actual != expected) {
                tmp.delete()
                return ModelSessionOpenResult.Unavailable("MODEL_HASH_MISMATCH", asset.assetPath)
            }
            if (!tmp.renameTo(target)) {
                return ModelSessionOpenResult.Unavailable("MODEL_ASSET_READ_FAILED", "rename failed")
            }
        }
        return try {
            val environment = OrtEnvironment.getEnvironment()
            var ep = "CPU"
            val session = OrtSession.SessionOptions().use { options ->
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                options.setIntraOpNumThreads(intraOpThreads)
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                val xnnAvailable = try {
                    OrtEnvironment.getAvailableProviders().contains(OrtProvider.XNNPACK)
                } catch (_: Throwable) {
                    false
                }
                if (xnnAvailable) {
                    try {
                        options.addXnnpack(mapOf("intra_op_num_threads" to intraOpThreads.toString()))
                        ep = "XNNPACK"
                        Log.i(TAG, "ORT EP: XNNPACK (intra_op_num_threads=$intraOpThreads)")
                    } catch (t: Throwable) {
                        ep = "CPU"
                        Log.w(TAG, "ORT addXnnpack failed, using CPU: ${t.message}")
                    }
                } else {
                    Log.i(TAG, "ORT EP: CPU (XNNPACK unavailable; threads=$intraOpThreads SEQUENTIAL)")
                }
                environment.createSession(target.absolutePath, options)
            }
            metaOut?.invoke(OpenMeta(executionProvider = ep, intraOpThreads = intraOpThreads))
            Log.i(TAG, "ORT session active EP=$ep threads=$intraOpThreads sha=${expected.take(12)}…")
            ModelSessionOpenResult.Ready(OrtInferenceSession(asset.id, session))
        } catch (error: Exception) {
            ModelSessionOpenResult.Unavailable("MODEL_SESSION_CREATE_FAILED", error.message.orEmpty())
        }
    }
}
