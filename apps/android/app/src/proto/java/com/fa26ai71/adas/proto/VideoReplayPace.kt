package com.fa26ai71.adas.proto

/**
 * Pure pacing / drop / log helpers for [VideoReplay] (JVM-testable).
 */
object VideoReplayPace {
    /**
     * Nanoseconds to sleep so presentation of [ptsUs] matches real time from
     * [startWallNs] / [startPtsUs]. Returns 0 when already late.
     */
    fun sleepNs(startWallNs: Long, startPtsUs: Long, ptsUs: Long, nowNs: Long): Long {
        val elapsedUs = ptsUs - startPtsUs
        if (elapsedUs <= 0L) return 0L
        val targetWallNs = startWallNs + elapsedUs * 1000L
        return (targetWallNs - nowNs).coerceAtLeast(0L)
    }

    /** Drop consumer delivery when the previous frame is still being handled. */
    fun shouldDeliverFrame(consumerBusy: Boolean): Boolean = !consumerBusy

    /** Log first 5 decoded frames (0..4) and every 100th thereafter. */
    fun shouldLogDecodedFrame(frameIndexZeroBased: Int): Boolean {
        if (frameIndexZeroBased < 0) return false
        return frameIndexZeroBased < 5 || frameIndexZeroBased % 100 == 0
    }
}
