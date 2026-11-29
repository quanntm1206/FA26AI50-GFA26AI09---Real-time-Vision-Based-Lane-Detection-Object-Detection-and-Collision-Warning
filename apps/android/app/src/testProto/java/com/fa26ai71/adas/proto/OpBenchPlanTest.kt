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
    fun durationExtraIsParsedAndBounded() {
        assertEquals(600, OpBenchPlan.parseDurationS("600"))
        assertEquals(600, OpBenchPlan.parseDurationS(" 600 "))
        assertEquals(0, OpBenchPlan.parseDurationS(null))
        assertEquals(0, OpBenchPlan.parseDurationS(""))
        assertEquals(0, OpBenchPlan.parseDurationS("abc"))
        assertEquals(0, OpBenchPlan.parseDurationS("-5"))
        assertEquals(OpBenchPlan.MAX_DURATION_S, OpBenchPlan.parseDurationS("999999"))
    }

    @Test
    fun timeBinsGroupByStartMinute() {
        // 3 inferences in minute 0 (10, 20, 30 ms), 2 in minute 1 (40, 50), none in minute 2, 1 in minute 3 (60)
        val start = doubleArrayOf(0.0, 1000.0, 59_999.0, 60_000.0, 119_000.0, 200_000.0)
        val lat = doubleArrayOf(10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        val bins = OpBenchPlan.timeBins(start, lat)
        assertEquals(listOf(0, 1, 3), bins.map { it.index })
        assertEquals(listOf(3, 2, 1), bins.map { it.n })
        assertEquals(20.0, bins[0].p50, 0.0)
        assertEquals(30.0, bins[0].p95, 0.0)
        assertEquals(40.0, bins[1].p50, 0.0)
        assertEquals(60.0, bins[2].p95, 0.0)
        assertTrue(OpBenchPlan.timeBins(DoubleArray(0), DoubleArray(0)).isEmpty())
    }

    @Test(expected = IllegalArgumentException::class)
    fun timeBinsRejectMismatchedSizes() {
        OpBenchPlan.timeBins(doubleArrayOf(0.0), doubleArrayOf(1.0, 2.0))
    }

    @Test
    fun sustainedStopsOnChargerThenLowBattery() {
        assertEquals("on_charger", OpBenchPlan.sustainedStop(plugged = 2, batteryPct = 10))
        assertEquals("battery_below_25", OpBenchPlan.sustainedStop(0, 24))
        assertNull(OpBenchPlan.sustainedStop(0, 25))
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
