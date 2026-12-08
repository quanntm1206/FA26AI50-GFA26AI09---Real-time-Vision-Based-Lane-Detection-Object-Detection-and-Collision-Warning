package com.fa26ai71.adas.inference

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json

object DeploymentModelManifest {
    private val json = Json {
        ignoreUnknownKeys = false
        isLenient = false
    }

    fun decodeStrict(
        source: String,
        requiredIds: Set<String>,
        allowedIds: Set<String> = requiredIds,
    ): List<ModelAsset> {
        require(requiredIds.isNotEmpty())
        require(allowedIds.containsAll(requiredIds))
        val payload = json.decodeFromString<Payload>(source)
        require(payload.protocolVersion == "1.0") { "unsupported model manifest protocol" }
        require(payload.models.keys.containsAll(requiredIds)) { "model manifest misses required runtime ids" }
        require(allowedIds.containsAll(payload.models.keys)) { "model manifest contains unsupported ids" }
        return payload.models.entries.sortedBy { it.key }.map { (id, entry) ->
            require(entry.path.startsWith("models/") && ".." !in entry.path.split('/')) {
                "model path must remain under models/"
            }
            ModelAsset(id, entry.path, entry.sha256, entry.modelType)
        }
    }
}

@Serializable
private data class Payload(
    @SerialName("protocol_version") val protocolVersion: String,
    val models: Map<String, ModelEntry>,
)

@Serializable
private data class ModelEntry(
    val path: String,
    val sha256: String,
    @SerialName("model_type") val modelType: String? = null,
)
