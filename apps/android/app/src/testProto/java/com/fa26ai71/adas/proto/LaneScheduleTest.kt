package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 1g: lane spacing from ego speed (F13); amendment 4 (L3): lane_every_max cap. */
class LaneScheduleTest {
    @Test
    fun oneLanePerThreeMetres() {
        assertEquals(7, LaneSchedule.everyNth(22 / 3.6, 14.0))   // 6.1 m/s: 0.49 s x 14 fps = 6.9
        assertEquals(3, LaneSchedule.everyNth(60 / 3.6, 14.0))   // 16.7 m/s: 0.18 s x 14 = 2.5 -> 3
        assertEquals(2, LaneSchedule.everyNth(100 / 3.6, 14.0))  // clamped to MIN_N
    }

    @Test
    fun slowOrStoppedIsCappedAndMissingInputsFallBack() {
        assertEquals(8, LaneSchedule.everyNth(0.0, 14.0))
        assertEquals(8, LaneSchedule.everyNth(0.2, 14.0))
        assertEquals(3, LaneSchedule.everyNth(null, 14.0))
        assertEquals(3, LaneSchedule.everyNth(10.0, 0.0))
        assertEquals(3, LaneSchedule.everyNth(10.0, Double.NaN))
    }

    @Test
    fun thermalPolicySpacingWinsWhenLarger() {
        assertEquals(5, LaneSchedule.withPolicy(5, 100 / 3.6, 14.0))
        assertEquals(7, LaneSchedule.withPolicy(3, 22 / 3.6, 14.0))
    }

    @Test
    fun fpsConfigAcceptsSpeedMode() {
        assertEquals(FpsConfig.LANE_EVERY_SPEED, FpsConfig.fromExtras(mapOf("lane_every" to "speed")).laneEvery)
        assertEquals(5, FpsConfig.fromExtras(mapOf("lane_every" to "5")).laneEvery)
        assertEquals("speed", FpsConfig.fromExtras(mapOf("lane_every" to "speed")).toJson().getString("lane_every"))
    }

    // ---- amendment 4 (L3): lane_every_max

    @Test
    fun noCapIsTheF13Behaviour() {
        for (kmh in listOf(0.0, 22.0, 60.0, 100.0)) {
            for (policy in listOf(2, 3, 5)) {
                assertEquals(
                    LaneSchedule.withPolicy(policy, kmh / 3.6, 14.0),
                    LaneSchedule.withPolicy(policy, kmh / 3.6, 14.0, LaneSchedule.NO_CAP),
                )
            }
        }
        assertEquals(7, LaneSchedule.withPolicy(3, 22 / 3.6, 14.0, 0))
    }

    @Test
    fun capLimitsTheSpeedSpacing() {
        assertEquals(4, LaneSchedule.withPolicy(3, 22 / 3.6, 14.0, 4))   // speed N 7 -> 4
        assertEquals(7, LaneSchedule.withPolicy(3, 22 / 3.6, 14.0, 8))   // cap above N: unchanged
        assertEquals(7, LaneSchedule.withPolicy(3, 22 / 3.6, 14.0, 7))   // cap equal to N: unchanged
        assertEquals(3, LaneSchedule.withPolicy(3, 60 / 3.6, 14.0, 4))   // N 3 already below the cap
        assertEquals(2, LaneSchedule.withPolicy(2, 60 / 3.6, 14.0, 2))   // smallest cap
        assertEquals(6, LaneSchedule.withPolicy(3, 0.0, 14.0, 6))        // stopped: MAX_N 8 -> 6
        assertEquals(3, LaneSchedule.withPolicy(3, null, 14.0, 4))       // no speed: FALLBACK_N 3 is below the cap
    }

    @Test
    fun capIsAppliedAfterThePolicyFloor() {
        // floor rule first: max(policy 5, speed N 2) = 5, then the cap 4 limits it (the cap wins over the policy spacing)
        assertEquals(5, LaneSchedule.withPolicy(5, 100 / 3.6, 14.0))
        assertEquals(4, LaneSchedule.withPolicy(5, 100 / 3.6, 14.0, 4))
        // a policy spacing at or below the cap is still a floor: max(3, 2) = 3, cap 4 leaves it
        assertEquals(3, LaneSchedule.withPolicy(3, 100 / 3.6, 14.0, 4))
        // policy N 2 (SEVERE every second frame in some versions) is never raised by the cap
        assertEquals(2, LaneSchedule.withPolicy(2, 100 / 3.6, 14.0, 8))
    }

    @Test
    fun cappedAndValidity() {
        assertEquals(4, LaneSchedule.capped(8, 4))
        assertEquals(3, LaneSchedule.capped(3, 4))
        assertEquals(8, LaneSchedule.capped(8, LaneSchedule.NO_CAP))
        assertTrue(LaneSchedule.isValidCap(0))
        for (n in 2..8) assertTrue(LaneSchedule.isValidCap(n))
        assertFalse(LaneSchedule.isValidCap(1))
        assertFalse(LaneSchedule.isValidCap(9))
        assertFalse(LaneSchedule.isValidCap(-1))
    }

    @Test(expected = IllegalArgumentException::class)
    fun capOneIsRejected() { LaneSchedule.capped(5, 1) }

    @Test(expected = IllegalArgumentException::class)
    fun capNineIsRejected() { LaneSchedule.withPolicy(3, 5.0, 14.0, 9) }

    @Test
    fun fpsConfigLaneEveryMax() {
        val speed = mapOf("lane_every" to "speed")
        assertEquals(0, FpsConfig.fromExtras(emptyMap()).laneEveryMax)
        assertEquals(0, FpsConfig().laneEveryMax)
        assertEquals(0, FpsConfig.fromExtras(speed).laneEveryMax)
        assertEquals(4, FpsConfig.fromExtras(speed + ("lane_every_max" to "4")).laneEveryMax)
        assertEquals(2, FpsConfig.fromExtras(speed + ("lane_every_max" to "2")).laneEveryMax)
        assertEquals(8, FpsConfig.fromExtras(speed + ("lane_every_max" to "8")).laneEveryMax)
        assertEquals(0, FpsConfig.fromExtras(speed + ("lane_every_max" to "0")).laneEveryMax)
        assertEquals(4, FpsConfig.fromExtras(speed + ("lane_every_max" to "4")).toJson().getInt("lane_every_max"))
        assertEquals(0, FpsConfig().toJson().getInt("lane_every_max"))
        assertTrue(FpsConfig.KEYS.contains("lane_every_max"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun fpsConfigRejectsCapOne() { FpsConfig.fromExtras(mapOf("lane_every" to "speed", "lane_every_max" to "1")) }

    @Test(expected = IllegalArgumentException::class)
    fun fpsConfigRejectsCapNine() { FpsConfig.fromExtras(mapOf("lane_every" to "speed", "lane_every_max" to "9")) }

    @Test(expected = IllegalArgumentException::class)
    fun fpsConfigRejectsNonNumericCap() { FpsConfig.fromExtras(mapOf("lane_every" to "speed", "lane_every_max" to "four")) }

    @Test(expected = IllegalArgumentException::class)
    fun fpsConfigRejectsCapWithoutSpeedSpacing() { FpsConfig.fromExtras(mapOf("lane_every" to "5", "lane_every_max" to "4")) }
}
