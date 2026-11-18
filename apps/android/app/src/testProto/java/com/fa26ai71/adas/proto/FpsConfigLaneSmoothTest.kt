package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 2 / 4: lane_smooth=v1|v2|v3, lane_curve=off|on. */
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

    @Test
    fun v3IsParsed() {
        val c = FpsConfig.fromExtras(mapOf("lane_smooth" to "v3"))
        assertEquals("v3", c.laneSmooth)
        assertEquals(true, c.laneLog)
        assertEquals(true, c.hudInterpolation)
        assertEquals("v3", c.toJson().getString("lane_smooth"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownValueThrows() {
        FpsConfig.fromExtras(mapOf("lane_smooth" to "v4"))
    }

    @Test
    fun laneCurveDefaultsOffAndParses() {
        assertEquals("off", FpsConfig.fromExtras(emptyMap()).laneCurve)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_curve" to "on")).laneCurve)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_curve" to "on")).toJson().getString("lane_curve"))
        assertTrue(FpsConfig.KEYS.contains("lane_curve"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneCurveRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_curve" to "yes")) }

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