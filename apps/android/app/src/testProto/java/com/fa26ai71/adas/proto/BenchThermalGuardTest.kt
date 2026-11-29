package com.fa26ai71.adas.proto

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchThermalGuardTest {
    @Test
    fun pauseDecisionIsSevereOrHotter() {
        assertFalse(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_NONE))
        assertFalse(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_LIGHT))
        assertFalse(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_MODERATE))
        assertTrue(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_SEVERE))
        assertTrue(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_CRITICAL))
        assertTrue(BenchThermalGuard.shouldPause(PowerManager.THERMAL_STATUS_EMERGENCY))
    }

    @Test
    fun awaitAccumulatesPauseSeconds() {
        var status = PowerManager.THERMAL_STATUS_SEVERE
        var sleeps = 0
        val paused = BenchThermalGuard.awaitBelowSevere(
            readStatus = { status },
            sleepMs = {
                sleeps++
                if (sleeps >= 2) status = PowerManager.THERMAL_STATUS_MODERATE
            },
            stepMs = 5_000L,
        )
        assertEquals(2, sleeps)
        assertEquals(10.0, paused, 1e-9)
        assertFalse(BenchThermalGuard.shouldPause(status))
    }
}
