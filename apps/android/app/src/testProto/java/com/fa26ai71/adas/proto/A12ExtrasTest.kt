package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** amendment 12: htp_perf (H1) and ttc_gate=on40e (C1). */
class A12ExtrasTest {
    @Test
    fun htpPerfDefaultsToBurstAndParses() {
        assertEquals("burst", FpsConfig.fromExtras(emptyMap()).htpPerf)
        for (m in listOf("burst", "sustained_high_performance", "high_performance", "balanced")) {
            val c = FpsConfig.fromExtras(mapOf("htp_perf" to m))
            assertEquals(m, c.htpPerf)
            assertEquals(m, c.toJson().getString("htp_perf"))
        }
        assertTrue("htp_perf" in FpsConfig.KEYS)
    }

    @Test(expected = IllegalArgumentException::class)
    fun htpPerfRejectsUnregistered() { FpsConfig.fromExtras(mapOf("htp_perf" to "extreme_power_saver")) }

    @Test
    fun qnnOptionsBurstIsTheShippedMap() {
        assertEquals(QnnLaneRuntime.QNN_OPTIONS, QnnLaneRuntime.qnnOptions("burst"))
        assertEquals("balanced", QnnLaneRuntime.qnnOptions("balanced")["htp_performance_mode"])
        assertEquals("htp", QnnLaneRuntime.qnnOptions("balanced")["backend_type"])
    }

    @Test
    fun on40eParsesAndKeepsOn40Rules() {
        val c = FpsConfig.fromExtras(mapOf("ttc_gate" to "on40e"))
        assertEquals("on40e", c.ttcGate)
        assertTrue(c.ttcGateOn40)
        assertEquals(40.0, TtcGate.maxRangeM(TtcGate.MODE_ON40E), 0.0)
        assertNull(TtcGate.stageGate(45.0, 3.0, TtcGate.MODE_ON40E, 20.0))   // > 40 m
        assertNull(TtcGate.stageGate(36.7, 1.2, TtcGate.MODE_ON40E, null))   // 30.6 m/s > 25
    }

    @Test
    fun on40eDropsClosingAboveEgoPlusMargin() {
        // 38 m, ttc 1.57 s -> 24.2 m/s closing (the 325 s oncoming truck): kept by on40, dropped by on40e at ego 15 m/s
        assertEquals(1.57, TtcGate.stageGate(38.0, 1.57)!!, 1e-9)
        assertNull(TtcGate.stageGate(38.0, 1.57, TtcGate.MODE_ON40E, 15.0))
        // a lead closing at 10 m/s with ego 15 m/s is kept; boundary ego + 3 exactly is kept
        assertEquals(2.0, TtcGate.stageGate(20.0, 2.0, TtcGate.MODE_ON40E, 15.0)!!, 1e-9)
        assertEquals(2.0, TtcGate.stageGate(36.0, 2.0, TtcGate.MODE_ON40E, 15.0)!!, 1e-9)
        assertNull(TtcGate.stageGate(36.02, 2.0, TtcGate.MODE_ON40E, 15.0))
    }

    @Test
    fun on40eNeedsAKnownEgoSpeedOfAtLeast3() {
        assertEquals(1.57, TtcGate.stageGate(38.0, 1.57, TtcGate.MODE_ON40E, null)!!, 1e-9)
        assertEquals(1.57, TtcGate.stageGate(38.0, 1.57, TtcGate.MODE_ON40E, 2.9)!!, 1e-9)
        assertFalse(TtcGate.closingAboveEgo(30.0, 20.0, TtcGate.MODE_ON40))
        assertTrue(TtcGate.closingAboveEgo(23.1, 20.0, TtcGate.MODE_ON40E))
    }

    @Test
    fun limitClosingOn40eUsesEgo() {
        val h = listOf(RangeSample(0L, 40.0), RangeSample(1_000_000_000L, 38.0))
        assertEquals(1.57, TtcGate.limitClosing(h, 1.57, TtcGate.MODE_ON40)!!, 1e-9)
        assertNull(TtcGate.limitClosing(h, 1.57, TtcGate.MODE_ON40E, 15.0))
        assertEquals(1.57, TtcGate.limitClosing(h, 1.57, TtcGate.MODE_ON40E, null)!!, 1e-9)
    }
}
