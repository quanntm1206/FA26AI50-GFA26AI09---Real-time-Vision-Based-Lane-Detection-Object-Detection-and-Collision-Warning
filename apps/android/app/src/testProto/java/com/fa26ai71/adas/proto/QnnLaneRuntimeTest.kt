package com.fa26ai71.adas.proto

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 1c: student lane on the Hexagon HTP (QnnLaneRuntime). */
class QnnLaneRuntimeTest {
    @Test
    fun htpVariantPinsTheQdqU16PerChannelFile() {
        val v = LaneVariants.ALL.getValue("ufldv2s800_htp")
        assertTrue(v.qnn)
        assertEquals(100, v.studentGrid)
        assertEquals(800, v.inputW); assertEquals(320, v.inputH)
        assertEquals("models/ufldv2s800_student_qdq_u16_pc.onnx", v.asset.assetPath)
        assertEquals("9028e7c522316cbd58f6c064d02c88a198a736ce3201028c1cccb0244a7a5c5b", v.asset.expectedSha256)
        assertTrue("ufldv2s800_htp" in BenchExtras.LANE_EXTRA)
        // QNN variants: the shipped student, the amendment 12 D1 and the amendment 13 D2 candidates
        assertEquals(listOf("ufldv2s800_htp", "ufldv2s800_a12d1_htp", "ufldv2s800_a13d2_htp"), LaneVariants.ALL.filterValues { it.qnn }.keys.toList())
    }

    @Test
    fun a13d2VariantPinsItsQdqFile() {
        val v = LaneVariants.ALL.getValue("ufldv2s800_a13d2_htp")
        assertTrue(v.qnn)
        assertEquals(100, v.studentGrid)
        assertEquals(800, v.inputW); assertEquals(320, v.inputH)
        assertEquals("models/ufldv2s800_student_a13d2_qdq_u16_pc.onnx", v.asset.assetPath)
        assertEquals("71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301", v.asset.expectedSha256)
        assertEquals("ufldv2s800_a13d2_htp", AppDefaults.LANE_MODEL)
    }

    @Test
    fun a12d1VariantPinsItsQdqFile() {
        val v = LaneVariants.ALL.getValue("ufldv2s800_a12d1_htp")
        assertTrue(v.qnn)
        assertEquals(100, v.studentGrid)
        assertEquals(800, v.inputW); assertEquals(320, v.inputH)
        assertEquals("models/ufldv2s800_student_a12d1_qdq_u16_pc.onnx", v.asset.assetPath)
        assertEquals("c1d4e1fb6119832c7e2bd53a7597d6318206801276c0ce8b759ba13a271c855c", v.asset.expectedSha256)
        // amendment 13: the app default is the D2 student
        assertEquals("ufldv2s800_a13d2_htp", AppDefaults.LANE_MODEL)
    }

    @Test
    fun cv2RgbToNchwBgr() {
        val rgb = floatArrayOf(255f, 0f, 51f, 0f, 102f, 255f) // HWC RGB, 2 pixels
        val out = FloatArray(6)
        rgbHwcToNchwBgr(rgb, out, 2)
        assertArrayEquals(floatArrayOf(51 / 255f, 1f, 0f, 102 / 255f, 1f, 0f), out, 1e-6f)
    }

    @Test
    fun qnnOptionsAreTheSpikeSettings() {
        assertEquals("htp", QnnLaneRuntime.QNN_OPTIONS["backend_type"])
        assertEquals("burst", QnnLaneRuntime.QNN_OPTIONS["htp_performance_mode"])
        assertTrue(QnnLaneRuntime.adspLibraryPath("/data/app/x/lib/arm64").startsWith("/data/app/x/lib/arm64;"))
    }

    @Test
    fun backendOfUnknownRuntimeIsNull() {
        assertNull(LaneVariants.backendOf(null))
    }
}
