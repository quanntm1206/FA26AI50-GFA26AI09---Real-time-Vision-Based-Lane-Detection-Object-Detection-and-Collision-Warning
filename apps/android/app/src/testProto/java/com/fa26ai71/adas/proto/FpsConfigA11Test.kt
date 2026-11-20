package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** amendment 11 extras: lane_exist_margin (A1), lane_grow (A2), lead_hold_recheck (L2). */
class FpsConfigA11Test {
    @Test
    fun defaultsAreTheCodeBefore() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals(0.0, d.laneExistMargin, 0.0)
        assertEquals(0.3, d.laneGrow, 0.0)
        assertEquals("off", d.leadHoldRecheck)
        assertTrue(FpsConfig.KEYS.containsAll(listOf("lane_exist_margin", "lane_grow", "lead_hold_recheck")))
    }

    @Test
    fun parsesRegisteredValues() {
        for (t in listOf("0.5", "1", "2", "3")) assertEquals(t.toDouble(), FpsConfig.fromExtras(mapOf("lane_exist_margin" to t)).laneExistMargin, 0.0)
        assertEquals(1.0, FpsConfig.fromExtras(mapOf("lane_grow" to "1")).laneGrow, 0.0)
        val c = FpsConfig.fromExtras(mapOf("lead_hold_recheck" to "on", "lane_exist_margin" to "2"))
        assertEquals("on", c.leadHoldRecheck)
        assertEquals(2.0, c.toJson().getDouble("lane_exist_margin"), 0.0)
        assertEquals("on", c.toJson().getString("lead_hold_recheck"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnregisteredMargin() { FpsConfig.fromExtras(mapOf("lane_exist_margin" to "1.5")) }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnregisteredGrow() { FpsConfig.fromExtras(mapOf("lane_grow" to "0.5")) }
}
