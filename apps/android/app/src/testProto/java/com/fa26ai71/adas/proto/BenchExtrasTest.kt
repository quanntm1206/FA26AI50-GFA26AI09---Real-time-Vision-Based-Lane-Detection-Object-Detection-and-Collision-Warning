package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class BenchExtrasTest {
    @Test
    fun lanePrecisionDefaultsToFp32() {
        val extras = BenchExtras.parse(null, null, null, null, null)
        assertEquals("fp32", extras.lanePrecision)
        assertEquals("fp32", extras.toHeaderJson().getString("lane_precision"))
    }

    @Test
    fun lanePrecisionAcceptsInt8() {
        val extras = BenchExtras.parse(null, null, null, null, null, "int8")
        assertEquals("int8", extras.lanePrecision)
        assertEquals("int8", extras.toHeaderJson().getString("lane_precision"))
    }

    @Test
    fun lanePrecisionAcceptsFp32() {
        val extras = BenchExtras.parse(null, null, null, null, null, "fp32")
        assertEquals("fp32", extras.lanePrecision)
    }

    @Test
    fun lanePrecisionRejectsBadValue() {
        try {
            BenchExtras.parse(null, null, null, null, null, "fp16")
            fail("expected unknown lane_precision")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("lane_precision"))
        }
    }

    @Test
    fun e5ModelsDefaultToDeployed() {
        val e = BenchExtras.parse(null, null, null, null, null)
        assertEquals(BenchExtras.DET_DEFAULT, e.detModel)
        assertEquals(BenchExtras.DET_E5, BenchExtras.DET_APP_DEFAULT)
        assertEquals("cpu", e.detBackend)
        assertEquals(BenchExtras.LANE_DEFAULT, e.laneModel)
    }

    @Test
    fun e5ModelsParse() {
        val e = BenchExtras.parse(null, "cv2", null, null, "fp32", "fp32", "yolo11n_tflite_544x960", "gpu", "clrnet640")
        assertEquals(BenchExtras.DET_E5, e.detModel)
        assertEquals("gpu", e.detBackend)
        assertEquals(BenchExtras.LANE_E5, e.laneModel)
        assertEquals("yolo11n_tflite_544x960", e.toHeaderJson().getString("det_model"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun e5LaneHasNoInt8() {
        BenchExtras.parse(null, null, null, null, null, "int8", null, null, "clrnet640")
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownDetBackendRejected() {
        BenchExtras.parse(null, null, null, null, null, null, null, "npu", null)
    }

    @Test
    fun detVariantAndGpuOptsParse() {
        val e = BenchExtras.parse(null, null, null, null, null, null, "yolo11n_tflite_544x960", "gpu", null, "384x672_int8", "tuned")
        assertEquals("384x672_int8", e.detVariant)
        assertEquals("tuned", e.gpuOpts)
        val d = BenchExtras.parse(null, null, null, null, null)
        assertEquals("", d.detVariant)
        assertEquals("default", d.gpuOpts)
    }

    @Test(expected = IllegalArgumentException::class)
    fun detVariantNeedsE5Model() {
        BenchExtras.parse(null, null, null, null, null, null, null, null, null, "384x672_int8", null)
    }

    @Test(expected = IllegalArgumentException::class)
    fun badDetVariantRejected() {
        BenchExtras.parse(null, null, null, null, null, null, "yolo11n_tflite_544x960", null, null, "384x672_fp32", null)
    }

    @Test
    fun ddVariantAccepted() {
        val e = BenchExtras.parse(null, null, null, null, null, null, "yolo11n_tflite_544x960", "gpu", null, "544x960_fp16_dd", "tuned")
        assertEquals("544x960_fp16_dd", e.detVariant)
    }
}
