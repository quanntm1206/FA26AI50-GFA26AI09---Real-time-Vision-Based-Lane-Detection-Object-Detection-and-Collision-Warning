package com.fa26ai71.adas.proto

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OpBenchPlanTest {
    @Test
    fun variantsCoverTheFourBenchRows() {
        assertEquals(setOf("op_qdq_htp", "op_fp32_cpu", "app_lane_htp", "app_det"), OpBenchPlan.VARIANTS.keys)
        assertEquals("cpu", OpBenchPlan.VARIANTS.getValue("op_fp32_cpu").backend)
        assertEquals(OpBenchPlan.Kind.TFLITE_DET, OpBenchPlan.VARIANTS.getValue("app_det").kind)
        assertTrue(OpBenchPlan.VARIANTS.getValue("op_qdq_htp").strictHtp)
    }

    @Test
    fun orderIsCounterbalanced() {
        val o = OpBenchPlan.order(listOf("a", "b", "c"))
        assertEquals(listOf(listOf("a", "b", "c"), listOf("c", "b", "a")), o)
        assertEquals(listOf("a", "b", "c"), OpBenchPlan.order(listOf("a", "b", "c"), 3)[2])
    }

    @Test
    fun dynamicDimsBecomeOne() {
        assertArrayEquals(longArrayOf(1, 3, 4), OpBenchPlan.resolveShape(longArrayOf(-1, 3, 4)))
        assertEquals(2 * 5 * 6 * 128 * 256, OpBenchPlan.elementCount(longArrayOf(2, 5, 6, 128, 256)))
        assertEquals(8, OpBenchPlan.elementCount(longArrayOf(8)))
    }

    @Test
    fun chargerBlocksTheStart() {
        assertEquals("on_charger", OpBenchPlan.startRefusal(plugged = 2, batteryPct = 80, thermalStatus = 0))
        assertEquals("on_charger", OpBenchPlan.startRefusal(plugged = 1, batteryPct = 80, thermalStatus = 0))
        assertEquals("battery_below_25", OpBenchPlan.startRefusal(0, 24, 0))
        assertEquals("thermal_status_1", OpBenchPlan.startRefusal(0, 60, 1))
        assertNull(OpBenchPlan.startRefusal(0, 25, 0))
        assertFalse(OpBenchPlan.onCharger(0))
    }

    @Test
    fun statsUseNearestRank() {
        val lat = DoubleArray(100) { (it + 1).toDouble() }
        val s = OpBenchPlan.stats(lat)
        assertEquals(50.0, s.p50, 0.0)
        assertEquals(95.0, s.p95, 0.0)
        assertEquals(50.5, s.mean, 1e-9)
        assertEquals(1000.0 / 50.5, s.hz, 1e-9)
        assertEquals(7.0, OpBenchPlan.stats(doubleArrayOf(7.0)).p95, 0.0)
    }
}
