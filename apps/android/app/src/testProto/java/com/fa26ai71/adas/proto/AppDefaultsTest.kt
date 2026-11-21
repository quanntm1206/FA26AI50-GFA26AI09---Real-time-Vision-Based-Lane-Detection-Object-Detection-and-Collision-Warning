package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 3: interactive default = F13, headless defaults unchanged. */
class AppDefaultsTest {
    @Test
    fun interactiveFpsIsF13() {
        val c = AppDefaults.interactiveFps()
        assertEquals("adaptive", c.detSchedule)
        assertEquals(FpsConfig.LANE_EVERY_SPEED, c.laneEvery)
        assertEquals("v2", c.laneSmooth)
        assertEquals(false, c.laneLog)
    }

    @Test
    fun f13Constants() {
        assertEquals("ufldv2s800_a13d2_htp", AppDefaults.LANE_MODEL)
        assertEquals("app_v9", AppDefaults.THERMAL_POLICY)
        assertEquals("adaptive", AppDefaults.DET_SCHEDULE)
        assertEquals("v2", AppDefaults.LANE_SMOOTH)
    }

    @Test
    fun headlessExtrasDefaultsUnchanged() {
        val c = FpsConfig.fromExtras(emptyMap())
        assertEquals(FpsConfig(), c)
        assertEquals("off", c.detSchedule)
        assertEquals(0, c.laneEvery)
        assertEquals("v1", c.laneSmooth)
        assertEquals(false, c.laneLog)
    }

    @Test
    fun laneModelIsRegisteredVariant() {
        assertTrue(AppDefaults.LANE_MODEL in LaneVariants.ALL.keys)
    }
}
