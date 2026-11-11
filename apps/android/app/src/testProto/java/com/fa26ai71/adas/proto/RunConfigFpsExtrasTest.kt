package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class RunConfigFpsExtrasTest {
    @Test
    fun defaultsAreAuto() {
        assertEquals(FpsConfig("off", 1, "auto", 0), FpsConfig.fromExtras(emptyMap()))
        assertEquals(FpsConfig("off", 1, "auto", 0), FpsConfig.fromExtras(mapOf("gpu_backend" to " ", "det_every" to null)))
    }

    @Test
    fun parsesEveryKey() {
        val c = FpsConfig.fromExtras(mapOf("det_schedule" to "adaptive", "det_every" to "3", "gpu_backend" to "opencl", "lane_every" to "5"))
        assertEquals(FpsConfig("adaptive", 3, "opencl", 5), c)
        assertEquals("opencl", c.toJson().getString("gpu_backend"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownBackendRejected() { FpsConfig.fromExtras(mapOf("gpu_backend" to "vulkan")) }

    @Test(expected = IllegalArgumentException::class)
    fun unknownScheduleRejected() { FpsConfig.fromExtras(mapOf("det_schedule" to "sometimes")) }

    @Test
    fun laneEveryValues() {
        for (n in listOf(0, 3, 5, 8)) assertEquals(n, FpsConfig.fromExtras(mapOf("lane_every" to "$n")).laneEvery)
        for (bad in listOf("1", "4", "x")) {
            try { FpsConfig.fromExtras(mapOf("lane_every" to bad)); throw AssertionError("accepted $bad") } catch (_: IllegalArgumentException) {}
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun detEveryOutOfRangeRejected() { FpsConfig.fromExtras(mapOf("det_every" to "4")) }
}
