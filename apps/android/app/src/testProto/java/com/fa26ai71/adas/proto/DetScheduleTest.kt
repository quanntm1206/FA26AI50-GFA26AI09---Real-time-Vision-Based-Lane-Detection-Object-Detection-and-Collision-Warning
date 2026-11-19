package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.DepthTrack
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 1: detector keyframes (user 2026-11-12: adaptive 3 levels). */
class DetScheduleTest {
    @Test
    fun noLeadRunsEveryThird() {
        assertEquals(3, DetSchedule.interval("adaptive", 1, leadInCorridor = false, leadTtcS = null, leadRangeM = null))
        assertFalse(DetSchedule.run(frameIdx = 11, lastDetIdx = 10, interval = 3))
        assertFalse(DetSchedule.run(12, 10, 3))
        assertTrue(DetSchedule.run(13, 10, 3))
    }

    @Test
    fun leadInCorridorRunsEverySecond() {
        assertEquals(2, DetSchedule.interval("adaptive", 1, leadInCorridor = true, leadTtcS = 9.0, leadRangeM = 40.0))
    }

    @Test
    fun boostsWhenLeadIsClose() {
        assertEquals(1, DetSchedule.interval("adaptive", 1, true, leadTtcS = 3.5, leadRangeM = 40.0))
        assertEquals(1, DetSchedule.interval("adaptive", 1, true, leadTtcS = null, leadRangeM = 12.0))
        assertEquals(1, DetSchedule.interval("adaptive", 1, true, leadTtcS = 4.0, leadRangeM = 40.0))   // boundary inclusive
    }

    @Test
    fun fixedAndOffModes() {
        assertEquals(1, DetSchedule.interval("off", 3, true, 2.0, 5.0))
        assertEquals(3, DetSchedule.interval("fixed", 3, true, 2.0, 5.0))     // fixed ignores the boost (control variant)
        assertTrue(DetSchedule.run(6, 5, 1))                                 // interval 1 = every frame after the last detection
    }

    @Test
    fun leadGapForcesADetectionBeforeTheEkfGapIsReached() {
        // EKF-h drops a track after max_gap_s 0.25 s (KITTI sweep: 3.3 Hz -> no TTC at all); with a lead the next frame must not
        // land more than MAX_LEAD_GAP_S = 0.2 s after the last detection
        assertEquals(0.2, DetSchedule.MAX_LEAD_GAP_S, 0.0)
        assertFalse(DetSchedule.leadGapForces(leadSeen = true, tS = 10.10, lastDetS = 10.0, frameDtS = 0.08))   // 0.18 s at the next frame
        assertTrue(DetSchedule.leadGapForces(leadSeen = true, tS = 10.13, lastDetS = 10.0, frameDtS = 0.08))    // 0.21 s
        assertFalse(DetSchedule.leadGapForces(leadSeen = false, tS = 11.0, lastDetS = 10.0, frameDtS = 0.08))  // no lead: no TTC to keep
    }

    @Test
    fun predictedFramesCarryRangeAndTtcOfTheLastDetection() {
        val carry = KeyframeCarry()
        val real = Track(4, DetBox(10f, 10f, 50f, 50f, 0.9f, 2, "car"), 0, 3, rangeM = 21.5, rangeSigmaM = 1.0)
        carry.remember(listOf(real), listOf(DepthTrack(4, 21.0, 20.8, null, 3.1, 0)))
        val pred = real.copy(box = real.box.copy(x1 = 12f, x2 = 52f), rangeM = null, rangeSigmaM = null, predicted = true)
        val newcomer = Track(9, DetBox(0f, 0f, 5f, 5f, 0.5f, 2, "car"), 0, 1, predicted = true)
        val (tracks, depth) = carry.apply(listOf(pred, newcomer))
        assertEquals(21.5, tracks[0].rangeM!!, 0.0)
        assertTrue(tracks[0].predicted)
        assertEquals(12f, tracks[0].box.x1, 0f)                              // the moved box is kept for display
        assertEquals(3.1, depth[0].ttcS!!, 0.0)                              // TTC frozen at the last real detection
        assertEquals(9, depth[1].trackId)                                    // parallel to tracks, empty for unknown ids
        assertNull(depth[1].ttcS)
        assertEquals(0, depth[1].level)
    }
}
