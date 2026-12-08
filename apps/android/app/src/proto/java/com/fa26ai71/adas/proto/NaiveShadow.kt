package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.warningLevel

/**
 * app_fps_protocol_v1 amendment 77 (two_tier): the amendment 74 NAIVE warning computed on the lead the pipeline already chose (N*).
 * No second detector, tracker or lead selection: per frame it takes the lead box and does what AdasPipeline does with range "app",
 * ttc "app", ttc_gate off and lead_debounce off:
 *  - range: on a detector frame, a lead box that passes [RangeLeadFilter.usableForRangeLead] gets [RangeSizePrior.estimateWithType] with the
 *    vehicle-type decision of the frame (null -> the class prior, = [RangeSizePrior.estimate]); one history sample per such frame
 *  - history: at most [HIST_MAX] samples, never cleared when the lead changes (as rangeHist with the gate off)
 *  - TTC: [TtcEstimator.ttc] on that history at the frame time; level: [warningLevel] 2.7 / 1.5 s, no hysteresis, no gate, no S12
 * Mirror: scripts/ext77/naive_shadow.py (control C1: reproduces the logged NAIVE range / level / onsets of the 74 runs exactly).
 */
class NaiveShadow(private val sizePrior: RangeSizePrior, private val bumperOffsetM: Double) {
    data class Out(val rangeM: Double?, val ttcS: Double?, val level: Int)

    private val hist = ArrayDeque<RangeSample>()

    fun reset() = hist.clear()

    /**
     * [lead] = the lead of this frame (null: nothing is sampled or returned); [runDet] = the detector ran on this frame (the lead box is a
     * real detection); [vehicleType] = (label, confidence) of the type voter on this frame, else null.
     */
    fun update(lead: Track?, runDet: Boolean, tNs: Long, fy: Double, imageW: Int, imageH: Int, vehicleType: Pair<String, Double>?): Out? {
        if (lead == null) return null
        var rangeM: Double? = null
        if (runDet && !lead.predicted && RangeLeadFilter.usableForRangeLead(lead.box, imageH)) {
            val b = lead.box
            rangeM = sizePrior.estimateWithType(
                className = b.className, boxHeightPx = b.h.toDouble(), fy = fy, vehicleType = vehicleType, bumperOffsetM = bumperOffsetM,
                boxX1 = b.x1.toDouble(), boxY1 = b.y1.toDouble(), boxX2 = b.x2.toDouble(), boxY2 = b.y2.toDouble(),
                imageW = imageW, imageH = imageH,
            )?.rangeM
            if (rangeM != null) {
                hist.addLast(RangeSample(tNs, rangeM))
                while (hist.size > HIST_MAX) hist.removeFirst()
            }
        }
        val ttc = TtcEstimator.ttc(hist.toList(), tNs)
        return Out(rangeM, ttc, warningLevel(ttc, TracksCsv.WARN_S, TracksCsv.CRITICAL_S))
    }

    companion object {
        const val HIST_MAX = 120

        /** two_tier values (amendment 77): off | visual (lead tier drawn from max(level, N* level); sounds stay on the OURS level). */
        val MODES = setOf("off", "visual")

        const val CSV_HEADER = "t_ns,video_ms,track_id,naive_range_m,naive_ttc_s,naive_level"

        fun csvRow(tNs: Long, videoMs: Long?, trackId: Int, n: Out): String =
            listOf(tNs, videoMs ?: "", trackId, n.rangeM ?: "", n.ttcS ?: "", n.level).joinToString(",")

        /** Drawn tier level of a frame: the OURS lead level, or the N* level when [visual] and it is higher. */
        fun displayLevel(level: Int, naive: Out?, visual: Boolean): Int = if (visual && naive != null) maxOf(level, naive.level) else level
    }
}
