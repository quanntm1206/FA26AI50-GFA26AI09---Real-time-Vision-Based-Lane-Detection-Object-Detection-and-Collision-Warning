package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 2: lane_smooth=v1|v2. */
class FpsConfigLaneSmoothTest {
    @Test
    fun defaultIsV1() {
        assertEquals("v1", FpsConfig.fromExtras(emptyMap()).laneSmooth)
        assertEquals("v1", FpsConfig().laneSmooth)
    }

    @Test
    fun v2IsParsed() {
        assertEquals("v2", FpsConfig.fromExtras(mapOf("lane_smooth" to "v2")).laneSmooth)
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownValueThrows() {
        FpsConfig.fromExtras(mapOf("lane_smooth" to "v3"))
    }

    @Test
    fun toJsonHasLaneSmooth() {
        val j = FpsConfig(laneSmooth = "v2").toJson()
        assertEquals("v2", j.getString("lane_smooth"))
        assertTrue(FpsConfig.KEYS.contains("lane_smooth"))
    }

    @Test
    fun laneLogOffByDefaultOnWithV2OrExplicit() {
        assertEquals(false, FpsConfig.fromExtras(emptyMap()).laneLog)
        assertEquals(true, FpsConfig.fromExtras(mapOf("lane_smooth" to "v2")).laneLog)
        assertEquals(true, FpsConfig.fromExtras(mapOf("lane_log" to "on")).laneLog)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_log" to "on")).toJson().getString("lane_log"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneLogRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_log" to "yes")) }
}