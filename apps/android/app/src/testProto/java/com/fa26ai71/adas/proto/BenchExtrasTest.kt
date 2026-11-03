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
}
