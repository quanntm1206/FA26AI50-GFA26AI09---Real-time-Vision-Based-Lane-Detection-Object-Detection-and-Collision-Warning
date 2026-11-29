package com.fa26ai71.adas.inference

import java.security.MessageDigest

data class ModelAsset(
    val id: String,
    val assetPath: String,
    val expectedSha256: String? = null,
    val modelType: String? = null,
) {
    init {
        require(id.isNotBlank())
        require(assetPath.isNotBlank())
        require(expectedSha256 == null || expectedSha256.matches(Regex("[0-9a-f]{64}")))
        require(modelType == null || modelType.isNotBlank())
    }

    fun integrityReason(modelBytes: ByteArray): String? {
        val expected = expectedSha256 ?: return "MODEL_HASH_UNPINNED"
        val actual = MessageDigest.getInstance("SHA-256")
            .digest(modelBytes)
            .joinToString("") { byte -> "%02x".format(byte) }
        return if (actual == expected) null else "MODEL_HASH_MISMATCH"
    }
}

data class ModelAssetState(
    val asset: ModelAsset,
    val available: Boolean,
    val reasonCode: String? = null,
)

class ModelAssetRegistry(
    assets: List<ModelAsset>,
) {
    private val assets = assets.toList()

    init {
        require(this.assets.map { it.id }.distinct().size == this.assets.size) {
            "model asset ids must be unique"
        }
    }

    fun resolve(availableAssetPaths: Set<String>): Map<String, ModelAssetState> =
        assets.associate { asset ->
            val available = asset.assetPath in availableAssetPaths
            asset.id to ModelAssetState(
                asset = asset,
                available = available,
                reasonCode = if (available) null else "MODEL_ASSET_MISSING",
            )
        }
}
