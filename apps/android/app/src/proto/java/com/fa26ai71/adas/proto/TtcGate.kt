package com.fa26ai71.adas.proto

/**
 * S1c TTC gate (app_fps_protocol_v1 amendment 5, extra `ttc_gate=on`). A TTC from [TtcEstimator] is only trusted when the range
 * history it was computed on is long enough and the object is near: a new far track gets a TTC of 1.8 s from two noisy ranges at
 * ~100 m (phone F16_r1 track 1352, frames 11822-11830) and warned.
 *
 * gate = history span (last t - first t) >= [MIN_HISTORY_S] AND last range <= [MAX_RANGE_M]. An empty history fails.
 *
 * S1d (amendment_5c, extra `ttc_gate=on40`): the same gate with the range limit [MAX_RANGE_M_S1D] (40 m) and, after [TtcEstimator], a
 * closing-speed bound: the TTC is dropped (null) when last range / ttc > [MAX_CLOSING_MPS] (25 m/s). No same-direction lead closes faster
 * on these roads; oncoming traffic beyond the median does (phone F18: 6-10 false warning onsets per run on targets at 52-60 m, labelled
 * false). `on` keeps S1c unchanged.
 *
 * Mirrored in scripts/phone/lead_debounce_replay.py (ttc_gate, limit_closing, --ttc-gate-mode).
 */
object TtcGate {
    const val MIN_HISTORY_S = 1.0
    const val MAX_RANGE_M = 60.0
    /** amendment_5c S1d: range limit of `ttc_gate=on40`. */
    const val MAX_RANGE_M_S1D = 40.0
    /** amendment_5c S1d: a TTC with range / ttc above this closing speed (m/s) is dropped by `ttc_gate=on40`. */
    const val MAX_CLOSING_MPS = 25.0
    /** A debounced lead that is not the candidate keeps its TTC only if it was LeadHold's lead within this many frames (current one included). */
    const val LEAD_RECENT_FRAMES = 3

    /** ttc_gate values (FpsConfig.TTC_GATE): off = no gate, on = S1c, on40 = S1d. */
    const val MODE_OFF = "off"
    const val MODE_ON = "on"
    const val MODE_ON40 = "on40"
    /**
     * amendment_12 C1 (`ttc_gate=on40e`): on40 plus an ego-relative closing bound: a same-direction lead cannot close faster than the ego
     * speed, so a TTC with range / ttc > ego + [EGO_MARGIN_MPS] is dropped when the fused ego speed is known and >= [EGO_MIN_MPS].
     */
    const val MODE_ON40E = "on40e"
    const val EGO_MARGIN_MPS = 3.0
    const val EGO_MIN_MPS = 3.0

    /** on40 rules apply (40 m range limit, 25 m/s closing bound, stage gate): on40 and on40e. */
    fun isOn40(mode: String): Boolean = mode == MODE_ON40 || mode == MODE_ON40E

    /** amendment_12 C1: true when [mode] is on40e and [closingMps] exceeds the known ego speed [egoMps] (>= EGO_MIN_MPS) + EGO_MARGIN_MPS. */
    fun closingAboveEgo(closingMps: Double, egoMps: Double?, mode: String): Boolean =
        mode == MODE_ON40E && egoMps != null && egoMps >= EGO_MIN_MPS && closingMps > egoMps + EGO_MARGIN_MPS

    /** Range limit of [mode]: [MAX_RANGE_M_S1D] for on40 / on40e, else [MAX_RANGE_M]. */
    fun maxRangeM(mode: String): Double = if (isOn40(mode)) MAX_RANGE_M_S1D else MAX_RANGE_M

    /**
     * [tNs] is the time of the frame the TTC is computed for; the rule uses the history only (kept for the call sites).
     * [mode] on (default, S1c) or on40 (S1d): only the range limit differs.
     */
    @Suppress("UNUSED_PARAMETER")
    fun gate(hist: List<RangeSample>, tNs: Long, mode: String = MODE_ON): Boolean {
        if (hist.isEmpty()) return false
        val spanS = (hist.last().tNs - hist.first().tNs) / 1e9
        return spanS >= MIN_HISTORY_S && hist.last().rangeM <= maxRangeM(mode)
    }

    /**
     * Closing-speed bound of S1d, applied to the [ttcS] that [TtcEstimator] computed on [hist]: null when the last range / ttc exceeds
     * [MAX_CLOSING_MPS]. Any other [mode], a null [ttcS] or an empty [hist] returns [ttcS] unchanged. A ttc of 0 s (range clamped) at a
     * range above 0 m is an infinite closing speed and is dropped.
     */
    fun limitClosing(hist: List<RangeSample>, ttcS: Double?, mode: String, egoMps: Double? = null): Double? {
        if (!isOn40(mode) || ttcS == null || hist.isEmpty()) return ttcS
        val rangeM = hist.last().rangeM
        val tooFast = if (ttcS <= 0.0) rangeM > 0.0 else rangeM / ttcS > MAX_CLOSING_MPS || closingAboveEgo(rangeM / ttcS, egoMps, mode)
        return if (tooFast) null else ttcS
    }

    /**
     * amendment_6d (F23): the on40 rule on a depth-stage TTC (ekf_h / ls5 of DepthTtcStage), which has no app range history:
     * null when the lead range is unknown or > [MAX_RANGE_M_S1D], or when range / ttc > [MAX_CLOSING_MPS]; else [ttcS].
     */
    fun stageGate(rangeM: Double?, ttcS: Double, mode: String = MODE_ON40, egoMps: Double? = null): Double? {
        if (rangeM == null || rangeM > MAX_RANGE_M_S1D) return null
        val tooFast = if (ttcS <= 0.0) rangeM > 0.0 else rangeM / ttcS > MAX_CLOSING_MPS || closingAboveEgo(rangeM / ttcS, egoMps, mode)
        return if (tooFast) null else ttcS
    }
}
