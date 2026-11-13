package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Test

/** app_fps_protocol_v1 amendment 1g: lane spacing from ego speed (F13). */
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
}
