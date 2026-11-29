package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.warningLevel
import java.util.Locale

/** One events.csv row: kind "warning" / "warning_end", [detail] = `level=<n>;track=<id>;ttc=<s or empty>;range=<m or empty>`. */
data class WarningRow(val tNs: Long, val kind: String, val detail: String)

/**
 * Warning events (app_fps_protocol_v1 amendment 5, EV). Fed once per frame with the warning level of the lead (the level of the lead's
 * tracks.csv row, see [leadLevel]); compares it with the previous frame's:
 *  - a rise from 0 to >= 1 writes a "warning" row at the frame's t_ns (level 1 -> 2 while held is not a new onset: no row);
 *  - a fall to 0 writes a "warning_end" row. Its track is the track of the warning being ended; ttc and range are of the current frame.
 * Always on: it only adds events.csv rows. Parsed by scripts/phone/lead_debounce_replay.py (kind == "warning", `level=`).
 * Cut-in rows (amendment 5, CI; cutin=on) are separate rows of kind "cutin" ([cutInRow]); they never count as lead warnings.
 */
class WarningEvents {
    private var prevLevel = 0
    private var onsetTrackId: Int? = null

    fun reset() {
        prevLevel = 0
        onsetTrackId = null
    }

    /** One frame: [level] of the lead (0 = none / Safe), [trackId] = lead track id (null = no lead), [ttcS] / [rangeM] of the lead (null = none). */
    fun update(tNs: Long, level: Int, trackId: Int?, ttcS: Double?, rangeM: Double?): WarningRow? {
        val lv = if (level < 0) 0 else level
        val prev = prevLevel
        prevLevel = lv
        return when {
            prev == 0 && lv >= 1 -> {
                onsetTrackId = trackId
                WarningRow(tNs, KIND_WARNING, detail(lv, trackId, ttcS, rangeM))
            }
            prev >= 1 && lv == 0 -> {
                val id = onsetTrackId ?: trackId
                onsetTrackId = null
                WarningRow(tNs, KIND_END, detail(0, id, ttcS, rangeM))
            }
            else -> null
        }
    }

    companion object {
        const val KIND_WARNING = "warning"
        const val KIND_END = "warning_end"
        /** cut-in warning (amendment 5, CI): events.csv kind "cutin", detail `track=<id>;tlc=<s>;range=<m>` (see [cutInDetail]) */
        const val KIND_CUTIN = "cutin"
        /** amendment 59 (onset_gate=s12): events.csv kind "S12_BLOCK", detail `track=<id>;closing=<m/s>;vlat=<m/s>;way=<osm way id>`. */
        const val KIND_S12_BLOCK = "S12_BLOCK"

        /** The events.csv row of a lead onset blocked by S12Gate at [tNs]. */
        fun s12BlockRow(tNs: Long, b: S12Block): WarningRow = WarningRow(
            tNs, KIND_S12_BLOCK,
            "track=${b.trackId};closing=${String.format(Locale.US, "%.3f", b.closingMps)};vlat=${String.format(Locale.US, "%.3f", b.vLatMps)};way=${b.wayId}",
        )

        /** amendment 49 (onset_gate=s9): events.csv kind "S9_BLOCK", detail `track=<id>;closing=<m/s>;xmed=<m>` (see [s9BlockRow]). */
        const val KIND_S9_BLOCK = "S9_BLOCK"

        /** The events.csv row of a lead onset blocked by S9Gate at [tNs]. */
        fun s9BlockRow(tNs: Long, b: S9Block): WarningRow = WarningRow(
            tNs, KIND_S9_BLOCK,
            "track=${b.trackId};closing=${String.format(Locale.US, "%.3f", b.closingMps)};xmed=${String.format(Locale.US, "%.3f", b.xMedM)}",
        )

        /** `track=<id>;tlc=<s>;range=<m or empty>` of a cut-in event (no commas: events.csv has three columns). */
        fun cutInDetail(trackId: Int, tlcS: Double, rangeM: Double?): String {
            fun num(v: Double?, digits: Int) =
                if (v == null || v.isNaN() || v.isInfinite()) "" else String.format(Locale.US, "%.${digits}f", v)
            return "track=$trackId;tlc=${num(tlcS, 3)};range=${num(rangeM, 2)}"
        }

        /** The events.csv row of a cut-in warning that started at [tNs]; independent of the lead's warning rows ([update]). */
        fun cutInRow(tNs: Long, ev: CutInEvent): WarningRow = WarningRow(tNs, KIND_CUTIN, cutInDetail(ev.trackId, ev.tlcS, ev.rangeM))

        /** `level=<n>;track=<id>;ttc=<s or empty>;range=<m or empty>` (no commas: events.csv has three columns). */
        fun detail(level: Int, trackId: Int?, ttcS: Double?, rangeM: Double?): String {
            fun num(v: Double?, digits: Int) =
                if (v == null || v.isNaN() || v.isInfinite()) "" else String.format(Locale.US, "%.${digits}f", v)
            return "level=$level;track=${trackId ?: ""};ttc=${num(ttcS, 3)};range=${num(rangeM, 2)}"
        }

        /**
         * Warning level of the lead of a frame, the same source as the `level` column of the lead's tracks.csv row (TracksCsv.row):
         * with a depth-stage TTC ([stageTtc]) the stage's level of the lead track ([stageLevel], null = no stage row = 0), else the
         * app TTC levels (TracksCsv.WARN_S / CRITICAL_S) of the lead's [ttcS]. No lead: [hasLead] false = 0.
         * amendment_6d fix: [stageGated] (ttc_gate=on40 with a depth-stage TTC) = [ttcS] is the gated lead TTC of AdasPipeline; a null
         * [ttcS] (dropped by TtcGate.stageGate) gives 0, else the stage level. Without it the F23 phone runs warned on the ungated level.
         */
        fun leadLevel(hasLead: Boolean, stageTtc: Boolean, stageLevel: Int?, ttcS: Double?, stageGated: Boolean = false): Int = when {
            !hasLead -> 0
            stageTtc && stageGated && ttcS == null -> 0
            stageTtc -> stageLevel ?: 0
            else -> warningLevel(ttcS, TracksCsv.WARN_S, TracksCsv.CRITICAL_S)
        }
    }
}
