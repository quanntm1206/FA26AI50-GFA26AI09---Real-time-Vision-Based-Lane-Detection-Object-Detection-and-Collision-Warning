package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

/** app_fps_protocol_v1 amendment 1e: thermal_policy app_v9 (v8 rules, caps 20 / 17 / 12 / 5, headroom step to 2.5). */
class ThermalPolicyV9Test {
    private fun v9(status: Int, headroom: Float = Float.NaN, tempC: Float = 30f, pct: Int = 50) =
        ThermalPolicy.decide(status, tempC, pct, false, version = 9, headroom = headroom)

    @Test
    fun capsByStatus() {
        assertEquals(20.0, v9(PowerManager.THERMAL_STATUS_NONE).targetFps, 0.0)
        assertEquals(17.0, v9(PowerManager.THERMAL_STATUS_LIGHT).targetFps, 0.0)
        assertEquals(12.0, v9(PowerManager.THERMAL_STATUS_MODERATE).targetFps, 0.0)
        assertEquals(5.0, v9(PowerManager.THERMAL_STATUS_SEVERE).targetFps, 0.0)
        assertEquals("v9_light", v9(PowerManager.THERMAL_STATUS_LIGHT).reason)
    }

    @Test
    fun headroomStepAndLaneSpacingAsV8() {
        assertEquals(17.0, v9(PowerManager.THERMAL_STATUS_NONE, 0.96f).targetFps, 0.0)
        assertEquals(2.5, v9(PowerManager.THERMAL_STATUS_SEVERE, 1.0f).targetFps, 0.0)
        assertEquals(3, v9(PowerManager.THERMAL_STATUS_LIGHT).laneEveryNth)
        assertEquals(5, v9(PowerManager.THERMAL_STATUS_MODERATE).laneEveryNth)
    }

    @Test
    fun stopRulesUnchangedAndV8Unchanged() {
        assertEquals(ThermalAction.STOP, v9(PowerManager.THERMAL_STATUS_CRITICAL).action)
        assertEquals(ThermalAction.STOP, v9(PowerManager.THERMAL_STATUS_NONE, tempC = 45f).action)
        assertEquals(15.0, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 50, false, version = 8).targetFps, 0.0)
    }
}
