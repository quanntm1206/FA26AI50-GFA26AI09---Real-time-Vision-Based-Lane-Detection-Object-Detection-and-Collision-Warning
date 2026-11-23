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

    /** amendment 16 (G1): interactive TTC stack = S0 (range v2m, ttc ekf_h, ttc_gate on40), lane_every unchanged (B = S7 not chosen) */
    @Test
    fun interactiveStackIsS0() {
        assertEquals(RunConfig(range = "v2m", ttc = "ekf_h", lead = "geo_hold"), AppDefaults.interactiveRunConfig())
        assertEquals("on40", AppDefaults.interactiveFps().ttcGate)
        assertTrue(AppDefaults.interactiveFps().ttcGateOn40)
        assertEquals(FpsConfig.LANE_EVERY_SPEED, AppDefaults.interactiveFps().laneEvery)
        assertTrue(AppDefaults.RANGE in RunConfig.RANGES && AppDefaults.TTC in RunConfig.TTCS)
        assertEquals("off", FpsConfig.fromExtras(emptyMap()).ttcGate)       // headless default unchanged
        assertEquals(RunConfig(), RunConfig.fromExtras(emptyMap()))          // headless range / ttc stay "app"
    }

    /** amendment 26 (G7): interactive lead = geo_hold; headless lead default unchanged ("app") */
    @Test
    fun interactiveLeadIsGeoHold() {
        assertEquals("geo_hold", AppDefaults.LEAD)
        assertTrue(AppDefaults.LEAD in RunConfig.LEADS)
        assertEquals("geo_hold", AppDefaults.interactiveRunConfig().lead)
        assertEquals("app", RunConfig.fromExtras(emptyMap()).lead)
    }

    @Test
    fun laneModelIsRegisteredVariant() {
        assertTrue(AppDefaults.LANE_MODEL in LaneVariants.ALL.keys)
    }
}
