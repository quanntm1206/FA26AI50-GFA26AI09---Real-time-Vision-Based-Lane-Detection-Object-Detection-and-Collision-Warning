package com.fa26ai71.adas.proto

/**
 * S1c TTC gate (app_fps_protocol_v1 amendment 5, extra `ttc_gate=on`). A TTC from [TtcEstimator] is only trusted when the range
 * history it was computed on is long enough and the object is near: a new far track gets a TTC of 1.8 s from two noisy ranges at
 * ~100 m (phone F16_r1 track 1352, frames 11822-11830) and warned.
 *
 * gate = history span (last t - first t) >= [MIN_HISTORY_S] AND last range <= [MAX_RANGE_M]. An empty history fails.
 * Mirrored in scripts/phone/lead_debounce_replay.py (ttc_gate).
 */
object TtcGate {
    const val MIN_HISTORY_S = 1.0
    const val MAX_RANGE_M = 60.0
    /** A debounced lead that is not the candidate keeps its TTC only if it was LeadHold's lead within this many frames (current one included). */
    const val LEAD_RECENT_FRAMES = 3

    /** [tNs] is the time of the frame the TTC is computed for; the rule uses the history only (kept for the call sites). */
    @Suppress("UNUSED_PARAMETER")
    fun gate(hist: List<RangeSample>, tNs: Long): Boolean {
        if (hist.isEmpty()) return false
        val spanS = (hist.last().tNs - hist.first().tNs) / 1e9
        return spanS >= MIN_HISTORY_S && hist.last().rangeM <= MAX_RANGE_M
    }
}
