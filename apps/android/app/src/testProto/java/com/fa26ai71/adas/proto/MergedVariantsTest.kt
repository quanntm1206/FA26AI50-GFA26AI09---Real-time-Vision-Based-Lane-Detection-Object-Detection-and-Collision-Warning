package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** app/exp-test-20261110 merges three branches; every lane variant and both E5 detector variants must survive the merge. */
class MergedVariantsTest {
    @Test
    fun allThreeTestLaneVariantsPresentWithBuildGuideSha() {
        val want = mapOf(
            "clrnet800" to "a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4",
            "clrnet800_rfs" to "0885f6e3384ff6d9b48675baee8b462085edfdf17e7d4984f022ee88ad343ab4",
            "ufldv2s800_gpu" to "3cfe458aa2770e537d9043c2617fb402e82254397a7a40008fad829e3666d2b4",
        )
        for ((name, sha) in want) {
            assertEquals(name, sha, LaneVariants.ALL.getValue(name).asset.expectedSha256)
        }
        assertEquals("clrnet800_rfs", PROTO_LANE_DEFAULT)
        assertTrue("ufldv2s800_gpu" in BenchExtras.LANE_EXTRA)
        // app_fps_protocol_v1: same student file with fp32 GPU compute
        assertTrue("ufldv2s800_gpu_fp32" in BenchExtras.LANE_EXTRA)
        val fp32 = LaneVariants.ALL.getValue("ufldv2s800_gpu_fp32")
        assertTrue(fp32.fp32 && fp32.studentGrid == 100)
        assertEquals(LaneVariants.ALL.getValue("ufldv2s800_gpu").asset.expectedSha256, fp32.asset.expectedSha256)
        assertTrue(!LaneVariants.ALL.getValue("ufldv2s800_gpu").fp32)
    }

    @Test
    fun benchAcceptsEveryTestLaneVariant() {
        // group D lane parity runs BenchActivity with lane_model clrnet800_rfs / ufldv2s800_gpu
        for (lm in listOf("clrnet800_rfs", "ufldv2s800_gpu")) {
            val x = BenchExtras.parse(null, null, null, null, null, laneModelRaw = lm)
            assertEquals(lm, x.laneModel)
        }
    }

    @Test
    fun bothE5DetectorVariantsResolve() {
        val json = File("src/proto/assets/models/e5_phone_variants.json").readText()
        assertEquals("24538cf743c4ed660d8f74b015595c54bc0c28baef4c9eec9aadb837510b9006",
            TfliteYoloDetector.variantAsset(json, "544x960_fp16").expectedSha256)
        assertEquals("d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f",
            TfliteYoloDetector.variantAsset(json, "544x960_fp16_dd").expectedSha256)
        assertEquals("544x960_fp16", ProtoActivity.PROTO_DET_VARIANT)
    }
}
