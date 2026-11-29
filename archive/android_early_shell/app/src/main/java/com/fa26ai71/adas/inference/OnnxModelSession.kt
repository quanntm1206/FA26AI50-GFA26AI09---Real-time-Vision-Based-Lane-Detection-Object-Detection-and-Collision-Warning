package com.fa26ai71.adas.inference

import android.content.res.AssetManager
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.FileNotFoundException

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
    fun open(assetManager: AssetManager, asset: ModelAsset): ModelSessionOpenResult {
        val modelBytes = try {
            assetManager.open(asset.assetPath).use { it.readBytes() }
        } catch (error: FileNotFoundException) {
            return ModelSessionOpenResult.Unavailable("MODEL_ASSET_MISSING", asset.assetPath)
        } catch (error: Exception) {
            return ModelSessionOpenResult.Unavailable("MODEL_ASSET_READ_FAILED", error.message.orEmpty())
        }
        asset.integrityReason(modelBytes)?.let { reason ->
            return ModelSessionOpenResult.Unavailable(reason, asset.assetPath)
        }

        return try {
            val environment = OrtEnvironment.getEnvironment()
            val session = OrtSession.SessionOptions().use { options ->
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                environment.createSession(modelBytes, options)
            }
            ModelSessionOpenResult.Ready(OrtInferenceSession(asset.id, session))
        } catch (error: Exception) {
            ModelSessionOpenResult.Unavailable("MODEL_SESSION_CREATE_FAILED", error.message.orEmpty())
        }
    }
}
