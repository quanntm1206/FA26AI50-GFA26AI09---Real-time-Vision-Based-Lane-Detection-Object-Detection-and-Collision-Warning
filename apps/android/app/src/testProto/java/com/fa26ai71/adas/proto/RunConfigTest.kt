package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RunConfigTest {
    @Test
    fun defaultsAreTheAppEstimators() {
        val c = RunConfig.fromExtras(emptyMap())
        assertEquals("app", c.range)
        assertEquals("app", c.ttc)
        assertNull(c.fy); assertNull(c.cx); assertNull(c.cy); assertNull(c.camH); assertNull(c.bumperM)
    }

    @Test
    fun parsesKittiReplayExtras() {
        val c = RunConfig.fromExtras(
            mapOf("range" to "fuc", "ttc" to "ekf_h", "fy" to "721.5377", "cx" to "609.5593", "cy" to "172.854",
                "cam_h" to "1.65", "bumper_m" to "0"),
        )
        assertEquals("fuc", c.range)
        assertEquals("ekf_h", c.ttc)
        assertEquals(721.5377, c.fy!!, 0.0)
        assertEquals(609.5593, c.cx!!, 0.0)
        assertEquals(172.854, c.cy!!, 0.0)
        assertEquals(1.65, c.camH!!, 0.0)
        assertEquals(0.0, c.bumperM!!, 0.0)
        assertEquals("fuc", c.toJson().getString("range"))
    }

    @Test
    fun blankValuesFallBackToDefaults() {
        val c = RunConfig.fromExtras(mapOf("range" to " ", "ttc" to "", "fy" to ""))
        assertEquals("app", c.range); assertEquals("app", c.ttc); assertNull(c.fy)
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownRangeRejected() { RunConfig.fromExtras(mapOf("range" to "lidar")) }

    @Test(expected = IllegalArgumentException::class)
    fun unknownTtcRejected() { RunConfig.fromExtras(mapOf("ttc" to "ls3")) }

    @Test(expected = IllegalArgumentException::class)
    fun nonNumericIntrinsicRejected() { RunConfig.fromExtras(mapOf("fy" to "abc")) }

    @Test(expected = IllegalArgumentException::class)
    fun fucNeedsCyWhenFyGiven() { RunConfig.fromExtras(mapOf("range" to "fuc", "fy" to "721.5")) }
}
