package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/** fps_cap (amendment 9, frequency sweep): parse, json and the min(policy cap, fps_cap) rule. */
class FpsCapTest {
    @Test
    fun defaultIsOffAndKeepsThePolicyCap() {
        val c = FpsConfig.fromExtras(emptyMap())
        assertEquals(0, c.fpsCap)
        assertEquals(20.0, c.effectiveCapFps(20.0), 0.0)
        assertEquals(0.0, c.effectiveCapFps(0.0), 0.0)
        assertEquals(0, c.toJson().getInt("fps_cap"))
    }

    @Test
    fun capLimitsThePolicyButNeverRaisesIt() {
        val c = FpsConfig.fromExtras(mapOf("fps_cap" to "10"))
        assertEquals(10, c.fpsCap)
        assertEquals(10.0, c.effectiveCapFps(20.0), 0.0)
        assertEquals(5.0, c.effectiveCapFps(5.0), 0.0)      // thermal MODERATE cap 5 stays
        assertEquals(10.0, c.effectiveCapFps(0.0), 0.0)     // policy without cap
        assertEquals(10, c.toJson().getInt("fps_cap"))
    }

    @Test
    fun rejectsUnregisteredValues() {
        assertThrows(IllegalArgumentException::class.java) { FpsConfig.fromExtras(mapOf("fps_cap" to "7")) }
        assertThrows(IllegalArgumentException::class.java) { FpsConfig.fromExtras(mapOf("fps_cap" to "x")) }
    }

    @Test
    fun sweepCombinationParses() {
        val c = FpsConfig.fromExtras(
            mapOf("fps_cap" to "15", "det_schedule" to "fixed", "det_every" to "3", "lane_every" to "3", "lane_smooth" to "v2"),
        )
        assertEquals(15, c.fpsCap)
        assertEquals("fixed", c.detSchedule)
        assertEquals(3, c.detEvery)
        assertEquals(3, c.laneEvery)
        assertEquals(true, FpsConfig.KEYS.contains("fps_cap"))
    }
}
