package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.DepthTrack
import com.fa26ai71.adas.proto.depth.warningLevel

/**
 * tracks.csv of app_test_protocol_v1: one row per track per processed frame, read by scripts/phone/kitti_replay_score.py and
 * depth_ttc_parity.py. Box floats / distances are written with Kotlin's shortest round-trip repr so the PC side sees the
 * exact values the phone used.
 */
object TracksCsv {
    const val HEADER = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted"
    /** App TTC (TtcEstimator) levels: dtt.ttc.warning_level thresholds of the protocol. */
    const val WARN_S = 2.7
    const val CRITICAL_S = 1.5

    /**
     * [d] = the depth stage output of this track (null without a stage); [stageTtc] = TTC comes from the stage (ttc ls5/ekf_h),
     * otherwise only the lead carries the app TTC [appLeadTtcS].
     */
    fun row(
        tNs: Long, frameId: Long, videoMs: Long?, tr: Track, d: DepthTrack?, appLeadTtcS: Double?, isLead: Boolean,
        stageTtc: Boolean = d != null,
    ): String {
        val ttc = if (stageTtc) d?.ttcS else if (isLead) appLeadTtcS else null
        val level = if (stageTtc) (d?.level ?: 0) else warningLevel(ttc, WARN_S, CRITICAL_S)
        val b = tr.box
        return listOf(
            tNs, frameId, videoMs ?: "", tr.id, b.className, b.score, b.x1, b.y1, b.x2, b.y2,
            tr.rangeM ?: "", d?.v2mM ?: "", ttc ?: "", level, if (isLead) 1 else 0, d?.fucStatus ?: "", if (tr.predicted) 1 else 0,
        ).joinToString(",")
    }
}
