package com.fa26ai71.adas.inference

import android.content.res.AssetManager
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileNotFoundException
import java.security.DigestInputStream
import java.security.MessageDigest

interface InferenceSession : AutoCloseable {
    val modelId: String
    val inputNames: Set<String>
    val outputNames: Set<String>

    fun run(inputs: Map<String, OnnxTensorLike>): OrtSession.Result
}

sealed interface ModelSessionOpenResult {
    data class Ready(val session: InferenceSession) : ModelSessionOpenResult

    data class Unavailable(
        val reasonCode: String,
        val detail: String,
    ) : ModelSessionOpenResult
}

private class OrtInferenceSession(
    override val modelId: String,
    private val session: OrtSession,
) : InferenceSession {
    override val inputNames: Set<String> = session.inputNames
    override val outputNames: Set<String> = session.outputNames

    override fun run(inputs: Map<String, OnnxTensorLike>): OrtSession.Result = session.run(inputs)

    override fun close() {
        session.close()
    }
}

object OnnxSessionFactory {
    /**
     * Streams the asset to [modelDir] (verifying SHA-256 while copying, once per hash) and lets ONNX Runtime map the
     * file itself, so the model never sits in the Java heap (178 MB model > 256 MB heap limit on the A73).
     */
    fun open(assetManager: AssetManager, asset: ModelAsset, modelDir: File): ModelSessionOpenResult {
        val expected = asset.expectedSha256 ?: return ModelSessionOpenResult.Unavailable("MODEL_HASH_UNPINNED", asset.assetPath)
        val target = File(modelDir, "$expected.onnx")
        if (!target.isFile) {
            val tmp = File(modelDir, "$expected.onnx.part")
            val actual = try {
                modelDir.mkdirs()
                val digest = MessageDigest.getInstance("SHA-256")
                assetManager.open(asset.assetPath).use { input ->
                    DigestInputStream(input, digest).use { din -> tmp.outputStream().use { out -> din.copyTo(out, 1 shl 20) } }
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
            if (!tmp.renameTo(target)) return ModelSessionOpenResult.Unavailable("MODEL_ASSET_READ_FAILED", "rename failed")
        }

        return try {
            val environment = OrtEnvironment.getEnvironment()
            val session = OrtSession.SessionOptions().use { options ->
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                environment.createSession(target.absolutePath, options)
            }
            ModelSessionOpenResult.Ready(OrtInferenceSession(asset.id, session))
        } catch (error: Exception) {
            ModelSessionOpenResult.Unavailable("MODEL_SESSION_CREATE_FAILED", error.message.orEmpty())
        }
    }
}
