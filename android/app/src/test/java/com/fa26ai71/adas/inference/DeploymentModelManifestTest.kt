package com.fa26ai71.adas.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class DeploymentModelManifestTest {
    @Test
    fun `strict manifest pins the exact deployment assets`() {
        val assets = DeploymentModelManifest.decodeStrict(
            """
            {
              "protocol_version": "1.0",
              "models": {
                "lane": {
                  "path": "models/lane_detector.onnx",
                  "sha256": "${"b".repeat(64)}"
                },
                "detector": {
                  "path": "models/object_detector.onnx",
                  "sha256": "${"a".repeat(64)}"
                }
              }
            }
            """.trimIndent(),
            requiredIds = setOf("detector", "lane"),
        )

        assertEquals(listOf("detector", "lane"), assets.map { it.id })
        assertEquals("a".repeat(64), assets.first().expectedSha256)
    }

    @Test
    fun `missing model or unsafe path is rejected`() {
        val missingLane = """
            {
              "protocol_version": "1.0",
              "models": {
                "detector": {
                  "path": "models/object_detector.onnx",
                  "sha256": "${"a".repeat(64)}"
                }
              }
            }
        """.trimIndent()
        assertThrows(IllegalArgumentException::class.java) {
            DeploymentModelManifest.decodeStrict(missingLane, setOf("detector", "lane"))
        }

        val unsafePath = missingLane.replace(
            "models/object_detector.onnx",
            "models/../object_detector.onnx",
        )
        assertThrows(IllegalArgumentException::class.java) {
            DeploymentModelManifest.decodeStrict(unsafePath, setOf("detector"))
        }
    }

    @Test
    fun `partial manifest can pin lane while detector remains unavailable`() {
        val source = """
            {
              "protocol_version": "1.0",
              "models": {
                "lane": {
                  "path": "models/lane_detector.onnx",
                  "sha256": "${"a".repeat(64)}",
                  "model_type": "ufld-r18"
                }
              }
            }
        """.trimIndent()

        val assets = DeploymentModelManifest.decodeStrict(
            source,
            requiredIds = setOf("lane"),
            allowedIds = setOf("detector", "lane"),
        )

        assertEquals("ufld-r18", assets.single().modelType)
    }
}
