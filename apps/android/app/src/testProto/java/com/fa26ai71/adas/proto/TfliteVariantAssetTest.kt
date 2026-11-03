package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class TfliteVariantAssetTest {
    private val json = """{"variants": {"yolo11n_e5_384x672_int8.tflite": {"sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "input_hw": [384, 672]}}}"""

    @Test
    fun variantMapsToAssetAndPinnedSha() {
        val a = TfliteYoloDetector.variantAsset(json, "384x672_int8")
        assertEquals("models/yolo11n_e5_384x672_int8.tflite", a.assetPath)
        assertEquals("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", a.expectedSha256)
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownVariantRejected() {
        TfliteYoloDetector.variantAsset(json, "320x576_fp16")
    }

    /** 1280x720 into each phone input: one scale (448x800 and 320x576 are height-limited), centred pads, image fits. */
    @Test
    fun letterboxForEveryVariantSize() {
        for ((h, w) in listOf(544 to 960, 448 to 800, 384 to 672, 320 to 576)) {
            val m = YoloDecode.letterboxMeta(1280, 720, w, h)
            assertEquals(minOf(w / 1280f, h / 720f), m.scale, 1e-6f)
            assertEquals((w - (1280 * m.scale).toInt()) / 2f, m.padX, 1e-6f)
            assertEquals((h - (720 * m.scale).toInt()) / 2f, m.padY, 1e-6f)
            assert((1280 * m.scale).toInt() <= w && (720 * m.scale).toInt() <= h)
        }
    }
}
