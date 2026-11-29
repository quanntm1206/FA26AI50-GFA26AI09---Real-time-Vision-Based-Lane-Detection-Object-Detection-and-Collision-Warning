package com.fa26ai71.adas.proto

/**
 * Lead debounce (app_fps_protocol_v1 amendment 4c, candidate S1, extra `lead_debounce=on`). Applied after [LeadSelector] and
 * [LeadHold]: the selector's choice of a frame is the candidate, the returned id is the lead the HUD, tracks.csv, the events and the
 * TTC warnings use.
 *
 * Rule (written in the protocol): a new lead track replaces the current one only when
 *  - it has been the candidate on >= [confirmFrames] consecutive frames, or
 *  - the current lead track has been absent from the tracks for >= [lostFrames] consecutive frames, or
 *  - its TTC is < [bypassTtcS] (safety bypass: immediate switch).
 * Implementation notes, where the rule text leaves a case open:
 *  - Without a current lead the candidate becomes the lead at once (there is nothing to hold, a warning must not wait).
 *  - A frame whose candidate is null, or is the current lead, ends the streak of any other track (consecutive frames).
 *  - A null candidate never replaces a present lead ("a new lead track replaces"); the lead ends when its track is absent for
 *    [lostFrames] frames, then the candidate (possibly null) takes over.
 *
 * Mirrored in scripts/phone/lead_debounce_replay.py (LeadDebounceMirror).
 */
class LeadDebounce(
    private val confirmFrames: Int = CONFIRM_FRAMES,
    private val lostFrames: Int = LOST_FRAMES,
    private val bypassTtcS: Double = BYPASS_TTC_S,
) {
    init {
        require(confirmFrames >= 1) { "confirmFrames $confirmFrames" }
        require(lostFrames >= 1) { "lostFrames $lostFrames" }
    }

    private var current: Int? = null
    private var pendingId: Int? = null
    private var pendingCount = 0
    private var missingCount = 0

    /** The debounced lead as of the last [update] (null = none). */
    val leadId: Int? get() = current

    fun reset() {
        current = null
        clearPending()
        missingCount = 0
    }

    /**
     * One frame. [candidateTrackId] / [candidateTtcS]: the selector's (LeadHold's) lead of this frame and its TTC (null = none /
     * unknown); [presentTrackIds]: the track ids of this frame. Returns the lead track id to use for this frame.
     */
    fun update(candidateTrackId: Int?, candidateTtcS: Double?, presentTrackIds: Set<Int>): Int? {
        val cur = current ?: return switchTo(candidateTrackId)
        missingCount = if (cur in presentTrackIds) 0 else missingCount + 1
        if (missingCount >= lostFrames) return switchTo(candidateTrackId)
        if (candidateTrackId == null || candidateTrackId == cur) {
            clearPending()
            return cur
        }
        if (candidateTtcS != null && !candidateTtcS.isNaN() && candidateTtcS < bypassTtcS) return switchTo(candidateTrackId)
        if (candidateTrackId == pendingId) {
            pendingCount++
        } else {
            pendingId = candidateTrackId
            pendingCount = 1
        }
        return if (pendingCount >= confirmFrames) switchTo(candidateTrackId) else cur
    }

    private fun switchTo(id: Int?): Int? {
        current = id
        missingCount = 0
        clearPending()
        return id
    }

    private fun clearPending() {
        pendingId = null
        pendingCount = 0
    }

    companion object {
        const val CONFIRM_FRAMES = 5
        const val LOST_FRAMES = 3
        const val BYPASS_TTC_S = 2.0
        /** amendment 4d (S1b, lead_debounce=on27): bypass at the Warning threshold of the TTC levels (DepthTtcStage, <= 2.7 s) */
        const val BYPASS_TTC_S1B = 2.7
    }
}
