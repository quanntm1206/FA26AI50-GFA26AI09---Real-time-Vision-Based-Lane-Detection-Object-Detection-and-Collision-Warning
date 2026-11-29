package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

/** app_fps_protocol_v1 L4: thermal_policy app_v8 (headroom-aware caps 15 / 12 / 10 / 5, one step down at headroom >= 0.95). */
class ThermalPolicyV8Test {
    private fun v8(status: Int, headroom: Float = Float.NaN, tempC: Float = 30f, pct: Int = 50) =
        ThermalPolicy.decide(status, tempC, pct, false, version = 8, headroom = headroom)

    @Test
    fun capsByStatusWithoutHeadroom() {
        assertEquals(15.0, v8(PowerManager.THERMAL_STATUS_NONE).targetFps, 0.0)
        assertEquals(12.0, v8(PowerManager.THERMAL_STATUS_LIGHT).targetFps, 0.0)
        assertEquals(10.0, v8(PowerManager.THERMAL_STATUS_MODERATE).targetFps, 0.0)
        val sev = v8(PowerManager.THERMAL_STATUS_SEVERE)
        assertEquals(ThermalAction.RUN, sev.action)
        assertEquals(5.0, sev.targetFps, 0.0)
        assertEquals("v8_severe", sev.reason)
    }

    @Test
    fun laneSpacingWidensWhenHot() {
        assertEquals(3, v8(PowerManager.THERMAL_STATUS_NONE).laneEveryNth)
        assertEquals(3, v8(PowerManager.THERMAL_STATUS_LIGHT).laneEveryNth)
        assertEquals(5, v8(PowerManager.THERMAL_STATUS_MODERATE).laneEveryNth)
        assertEquals(5, v8(PowerManager.THERMAL_STATUS_SEVERE).laneEveryNth)
    }

    @Test
    fun highHeadroomStepsOneLevelDown() {
        assertEquals(15.0, v8(PowerManager.THERMAL_STATUS_NONE, 0.80f).targetFps, 0.0)
        val n = v8(PowerManager.THERMAL_STATUS_NONE, 0.96f)
        assertEquals(12.0, n.targetFps, 0.0)
        assertEquals("v8_none_headroom", n.reason)
        assertEquals(10.0, v8(PowerManager.THERMAL_STATUS_LIGHT, 0.95f).targetFps, 0.0)
        assertEquals(5.0, v8(PowerManager.THERMAL_STATUS_MODERATE, 0.99f).targetFps, 0.0)
        assertEquals(2.5, v8(PowerManager.THERMAL_STATUS_SEVERE, 1.05f).targetFps, 0.0)
    }

    @Test
    fun stopRulesUnchanged() {
        assertEquals(ThermalAction.STOP, v8(PowerManager.THERMAL_STATUS_CRITICAL).action)
        assertEquals(ThermalAction.STOP, v8(PowerManager.THERMAL_STATUS_NONE, tempC = 45f).action)
        assertEquals(ThermalAction.STOP, v8(PowerManager.THERMAL_STATUS_NONE, pct = 15).action)
    }

    @Test
    fun v4DefaultUnchanged() {
        val d = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 50, false, version = ThermalPolicy.APP_DEFAULT_VERSION)
        assertEquals(8.0, d.targetFps, 0.0)
        assertEquals(4, ThermalPolicy.APP_DEFAULT_VERSION)
    }
}
