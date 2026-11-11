package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.DepthTrack

/**
 * app_fps_protocol_v1 amendment 1 (user 2026-11-12): detector keyframes. adaptive = every 3rd frame without a lead, every 2nd with a
 * lead in the corridor, every frame when the lead's TTC <= [BOOST_TTC_S] or range <= [BOOST_RANGE_M]; fixed = every [every] frames
 * (control variant); off = every frame. Frames in between use SimpleTracker.predict (display / association only).
 */
object DetSchedule {
    const val BOOST_TTC_S = 4.0
    const val BOOST_RANGE_M = 15.0
    val MODES = setOf("off", "adaptive", "fixed")

    fun interval(mode: String, every: Int, leadInCorridor: Boolean, leadTtcS: Double?, leadRangeM: Double?): Int = when (mode) {
        "fixed" -> every.coerceAtLeast(1)
        "adaptive" -> when {
            (leadTtcS != null && leadTtcS <= BOOST_TTC_S) || (leadRangeM != null && leadRangeM <= BOOST_RANGE_M) -> 1
            leadInCorridor -> 2
            else -> 3
        }
        else -> 1
    }

    fun run(frameIdx: Long, lastDetIdx: Long, interval: Int): Boolean = frameIdx - lastDetIdx >= interval
}

/**
 * Keeps range / TTC of the last frame with a real detection, so predicted frames never feed the range / TTC filters (they would
 * see extrapolated box heights): [apply] copies range from the last real track and returns a depth list parallel to the tracks.
 */
class KeyframeCarry {
    private var lastTracks: Map<Int, Track> = emptyMap()
    private var lastDepth: Map<Int, DepthTrack> = emptyMap()

    fun remember(tracks: List<Track>, depth: List<DepthTrack>) {
        lastTracks = tracks.associateBy { it.id }
        lastDepth = depth.associateBy { it.trackId }
    }

    fun apply(predicted: List<Track>): Pair<List<Track>, List<DepthTrack>> {
        val tracks = predicted.map { p ->
            lastTracks[p.id]?.let { p.copy(rangeM = it.rangeM, rangeSigmaM = it.rangeSigmaM, decorative = it.decorative) } ?: p
        }
        return tracks to tracks.map { lastDepth[it.id] ?: DepthTrack(it.id, null, null, null, null, 0) }
    }

    fun clear() { lastTracks = emptyMap(); lastDepth = emptyMap() }
}
