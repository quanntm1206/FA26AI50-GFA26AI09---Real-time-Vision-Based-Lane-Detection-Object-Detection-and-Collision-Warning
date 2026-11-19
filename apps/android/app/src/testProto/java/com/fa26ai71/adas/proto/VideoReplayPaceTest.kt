package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoReplayPaceTest {
    @Test
    fun sleepNsZeroWhenAtOrPastTarget() {
        val startWall = 1_000_000_000L
        val startPts = 100L
        // elapsed 0 -> no sleep
        assertEquals(0L, VideoReplayPace.sleepNs(startWall, startPts, startPts, startWall))
        // late by 5ms
        val pts = startPts + 10_000L // 10ms of media
        val now = startWall + 15_000_000L // 15ms wall
        assertEquals(0L, VideoReplayPace.sleepNs(startWall, startPts, pts, now))
    }

    @Test
    fun sleepNsMatchesPtsDelta() {
        val startWall = 0L
        val startPts = 0L
        val pts = 33_333L // ~33.333 ms
        val now = 0L
        assertEquals(33_333_000L, VideoReplayPace.sleepNs(startWall, startPts, pts, now))
        // 10ms already elapsed -> 23.333ms left
        assertEquals(23_333_000L, VideoReplayPace.sleepNs(startWall, startPts, pts, 10_000_000L))
    }

    @Test
    fun shouldDeliverFrameDropsWhenBusy() {
        assertTrue(VideoReplayPace.shouldDeliverFrame(consumerBusy = false))
        assertFalse(VideoReplayPace.shouldDeliverFrame(consumerBusy = true))
    }

    @Test
    fun shouldLogDecodedFrameFirstFiveAndEveryHundred() {
        for (i in 0..4) assertTrue("frame $i", VideoReplayPace.shouldLogDecodedFrame(i))
        assertFalse(VideoReplayPace.shouldLogDecodedFrame(5))
        assertFalse(VideoReplayPace.shouldLogDecodedFrame(99))
        assertTrue(VideoReplayPace.shouldLogDecodedFrame(100))
        assertTrue(VideoReplayPace.shouldLogDecodedFrame(200))
        assertFalse(VideoReplayPace.shouldLogDecodedFrame(-1))
    }
}
