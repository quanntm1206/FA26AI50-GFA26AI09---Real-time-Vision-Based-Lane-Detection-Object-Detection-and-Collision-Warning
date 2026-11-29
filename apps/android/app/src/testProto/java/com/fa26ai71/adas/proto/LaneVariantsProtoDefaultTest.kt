package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LaneVariantsProtoDefaultTest {
    @Test
    fun protoDefaultIsTheRfsVariantWithTheBaseContract() {
        val rfs = LaneVariants.ALL.getValue(PROTO_LANE_DEFAULT)
        val base = LaneVariants.ALL.getValue("clrnet800")
        assertEquals("models/clrnet-r18-rfs-s29.onnx", rfs.asset.assetPath)
        assertEquals("0885f6e3384ff6d9b48675baee8b462085edfdf17e7d4984f022ee88ad343ab4", rfs.asset.expectedSha256)
        assertEquals(base.inputW to base.inputH, rfs.inputW to rfs.inputH)
        assertTrue(rfs.bnTflite == null)
    }

    @Test
    fun benchDefaultUnchanged() {
        assertEquals("clrnet800", BenchExtras.LANE_DEFAULT)
    }
}
