package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

class ThermalPolicyTest {
    @Test
    fun mapsStatusToCaps() {
        val none = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 50, false)
        assertEquals(ThermalAction.RUN, none.action)
        assertEquals(10.0, none.targetFps, 0.0)
        assertEquals(2, none.laneEveryNth)

        val light = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_LIGHT, 30f, 50, false)
        assertEquals(10.0, light.targetFps, 0.0)

        val mod = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false)
        assertEquals(5.0, mod.targetFps, 0.0)
        assertEquals(3, mod.laneEveryNth)

        val sev = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_SEVERE, 30f, 50, false)
        assertEquals(ThermalAction.PAUSE_INFERENCE, sev.action)

        val crit = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_CRITICAL, 30f, 50, false)
        assertEquals(ThermalAction.STOP, crit.action)

        val hot = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 45f, 50, false)
        assertEquals(ThermalAction.STOP, hot.action)

        val bat = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 15, false)
        assertEquals(ThermalAction.STOP, bat.action)

        val charging = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 10, true)
        assertEquals(ThermalAction.RUN, charging.action)
    }
}
