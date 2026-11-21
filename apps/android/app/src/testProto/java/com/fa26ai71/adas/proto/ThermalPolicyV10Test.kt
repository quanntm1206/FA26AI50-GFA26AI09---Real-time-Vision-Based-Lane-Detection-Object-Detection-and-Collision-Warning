package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

/** app_fps_protocol_v1 amendment 18 (G3): thermal_policy app_v10 = v9 with the MODERATE headroom step at 10 FPS instead of 5. */
class ThermalPolicyV10Test {
    private fun d(version: Int, status: Int, headroom: Float = Float.NaN, tempC: Float = 30f, pct: Int = 50) =
        ThermalPolicy.decide(status, tempC, pct, false, version = version, headroom = headroom)

    @Test
    fun onlyTheModerateHeadroomCapDiffersFromV9() {
        assertEquals(5.0, d(9, PowerManager.THERMAL_STATUS_MODERATE, 0.95f).targetFps, 0.0)
        assertEquals(10.0, d(10, PowerManager.THERMAL_STATUS_MODERATE, 0.95f).targetFps, 0.0)
        assertEquals("v10_moderate_headroom", d(10, PowerManager.THERMAL_STATUS_MODERATE, 0.95f).reason)
        val statuses = listOf(PowerManager.THERMAL_STATUS_NONE, PowerManager.THERMAL_STATUS_LIGHT, PowerManager.THERMAL_STATUS_MODERATE,
            PowerManager.THERMAL_STATUS_SEVERE)
        for (s in statuses) for (h in listOf(Float.NaN, 0.5f, 0.94f, 0.95f, 1.0f)) {
            if (s == PowerManager.THERMAL_STATUS_MODERATE && !h.isNaN() && h >= ThermalPolicy.V8_HEADROOM_STEP) continue
            val a = d(9, s, h)
            val b = d(10, s, h)
            assertEquals("status $s headroom $h fps", a.targetFps, b.targetFps, 0.0)
            assertEquals("status $s headroom $h lane", a.laneEveryNth, b.laneEveryNth)
            assertEquals(a.action, b.action)
        }
        assertEquals(5, d(10, PowerManager.THERMAL_STATUS_MODERATE, 0.95f).laneEveryNth)
    }

    @Test
    fun stopRulesUnchanged() {
        assertEquals(ThermalAction.STOP, d(10, PowerManager.THERMAL_STATUS_CRITICAL).action)
        assertEquals(ThermalAction.STOP, d(10, PowerManager.THERMAL_STATUS_NONE, tempC = 45f).action)
        assertEquals(ThermalAction.STOP, d(10, PowerManager.THERMAL_STATUS_NONE, pct = 15).action)
    }
}
