package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

class ThermalPolicyTest {
    @Test
    fun mapsStatusToCaps() {
        val none = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 50, false)
        assertEquals(ThermalAction.RUN, none.action)
        assertEquals(8.0, none.targetFps, 0.0)
        assertEquals(3, none.laneEveryNth)
        assertEquals("none", none.reason)

        val light = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_LIGHT, 30f, 50, false)
        assertEquals(ThermalAction.RUN, light.action)
        assertEquals(6.0, light.targetFps, 0.0)
        assertEquals(3, light.laneEveryNth)
        assertEquals("light", light.reason)

        val mod = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false, version = 1)
        assertEquals(3.0, mod.targetFps, 0.0)
        assertEquals(5, mod.laneEveryNth)
        assertEquals("moderate", mod.reason)

        val sev = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_SEVERE, 30f, 50, false, version = 1)
        assertEquals(ThermalAction.PAUSE_INFERENCE, sev.action)

        val crit = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_CRITICAL, 30f, 50, false)
        assertEquals(ThermalAction.STOP, crit.action)

        val hot = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 45f, 50, false)
        assertEquals(ThermalAction.STOP, hot.action)

        val bat = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 15, false)
        assertEquals(ThermalAction.STOP, bat.action)

        val charging = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 10, true)
        assertEquals(ThermalAction.RUN, charging.action)
        assertEquals(8.0, charging.targetFps, 0.0)
        assertEquals(3, charging.laneEveryNth)
    }

    @Test
    fun v3LaneEverySecondFrameAtSevereOnly() {
        val sev = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_SEVERE, 30f, 50, false, version = 3)
        assertEquals(ThermalAction.RUN, sev.action)
        assertEquals(2.5, sev.targetFps, 0.0)
        assertEquals(2, sev.laneEveryNth)
        assertEquals(5, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false, version = 3).laneEveryNth)
        assertEquals(ThermalAction.STOP, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_CRITICAL, 30f, 50, false, version = 3).action)
    }

    @Test
    fun v4HeadroomHysteresisV5V6() {
        val sev = PowerManager.THERMAL_STATUS_SEVERE
        fun v4(h: Float, prev: Int) = ThermalPolicy.decide(sev, 30f, 50, false, version = 4, headroom = h, prevLaneEveryNth = prev).laneEveryNth
        assertEquals(5, v4(Float.NaN, 2))
        assertEquals(2, v4(1.00f, 5))
        assertEquals(5, v4(1.12f, 2))
        assertEquals(2, v4(1.07f, 2))   // inside the band: keep previous
        assertEquals(5, v4(1.07f, 5))
        assertEquals(3, ThermalPolicy.decide(sev, 30f, 50, false, version = 5).laneEveryNth)
        val v6 = ThermalPolicy.decide(sev, 30f, 50, false, version = 6)
        assertEquals(2.0, v6.targetFps, 0.0)
        assertEquals(2, v6.laneEveryNth)
        assertEquals(4, ThermalPolicy.APP_DEFAULT_VERSION)
        // below SEVERE, v4-v6 equal v2
        for (v in 4..6) assertEquals(ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false),
            ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false, version = v))
    }

    @Test
    fun v2DegradesInsteadOfPausing() {
        val mod = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_MODERATE, 30f, 50, false)
        assertEquals(ThermalAction.RUN, mod.action)
        assertEquals(5.0, mod.targetFps, 0.0)
        assertEquals(5, mod.laneEveryNth)

        val sev = ThermalPolicy.decide(PowerManager.THERMAL_STATUS_SEVERE, 30f, 50, false)
        assertEquals(ThermalAction.RUN, sev.action)
        assertEquals(2.5, sev.targetFps, 0.0)
        assertEquals(5, sev.laneEveryNth)
        assertEquals("severe_degraded", sev.reason)

        // hard stops unchanged in v2
        assertEquals(ThermalAction.STOP, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_CRITICAL, 30f, 50, false).action)
        assertEquals(ThermalAction.STOP, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 45f, 50, false).action)
        assertEquals(ThermalAction.STOP, ThermalPolicy.decide(PowerManager.THERMAL_STATUS_NONE, 30f, 15, false).action)
    }
}