package com.fa26ai71.adas.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelAssetRegistryTest {
    @Test
    fun `missing assets remain unavailable instead of producing placeholder inference`() {
        val registry = ModelAssetRegistry(
            listOf(
                ModelAsset("detector", "models/yolov10n.onnx"),
                ModelAsset("lane", "models/ufld_r18.onnx"),
            ),
        )

        val states = registry.resolve(setOf("models/yolov10n.onnx"))

        assertTrue(states.getValue("detector").available)
        assertFalse(states.getValue("lane").available)
        assertEquals("MODEL_ASSET_MISSING", states.getValue("lane").reasonCode)
    }

    @Test
    fun `model bytes require a pinned matching digest`() {
        val bytes = "model".toByteArray()
        val pinned = ModelAsset(
            "detector",
            "models/detector.onnx",
            "9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4",
        )

        assertNull(pinned.integrityReason(bytes))
        assertEquals(
            "MODEL_HASH_MISMATCH",
            pinned.copy(expectedSha256 = "a".repeat(64)).integrityReason(bytes),
        )
        assertEquals(
            "MODEL_HASH_UNPINNED",
            pinned.copy(expectedSha256 = null).integrityReason(bytes),
        )
    }
}
