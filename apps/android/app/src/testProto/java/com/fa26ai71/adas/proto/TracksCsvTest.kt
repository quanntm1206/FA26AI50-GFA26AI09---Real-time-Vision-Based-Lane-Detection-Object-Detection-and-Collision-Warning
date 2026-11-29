package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.DepthTrack
import org.junit.Assert.assertEquals
import org.junit.Test

class TracksCsvTest {
    private val box = DetBox(10.5f, 20.25f, 110.5f, 90.75f, 0.875f, 2, "car")

    @Test
    fun headerHasTheProtocolColumns() {
        assertEquals(
            "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted",
            TracksCsv.HEADER,
        )
    }

    @Test
    fun stageRowUsesPerTrackTtcAndExactBoxFloats() {
        val tr = Track(id = 7, box = box, age = 3, hits = 3, rangeM = 12.3456789)
        val d = DepthTrack(7, 12.3456789, 13.9456789, "fused", 2.25, 1)
        assertEquals(
            "123,4,500,7,car,0.875,10.5,20.25,110.5,90.75,12.3456789,13.9456789,2.25,1,1,fused,0",
            TracksCsv.row(123L, 4L, 500L, tr, d, appLeadTtcS = null, isLead = true),
        )
    }

    @Test
    fun appRowGivesTtcOnlyToTheLeadAndLevelFromThresholds() {
        val tr = Track(id = 7, box = box, age = 3, hits = 3, rangeM = 20.0)
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,20.0,,1.4,2,1,,0",
            TracksCsv.row(1L, 2L, null, tr, null, appLeadTtcS = 1.4, isLead = true),
        )
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,20.0,,,0,0,,0",
            TracksCsv.row(1L, 2L, null, tr, null, appLeadTtcS = 1.4, isLead = false),
        )
    }

    @Test
    fun stageGatedLeadRowLogsTheGatedTtcAndLevelZeroWhenDropped() {
        val tr = Track(id = 7, box = box, age = 3, hits = 3, rangeM = 60.0)
        val d = DepthTrack(7, 60.0, 61.0, "fused", 2.0, 1)
        // gate dropped the TTC (lead at 60 m): level 0, empty ttc
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,60.0,61.0,,0,1,fused,0",
            TracksCsv.row(1L, 2L, null, tr, d, appLeadTtcS = null, isLead = true, stageTtc = true, stageGated = true),
        )
        // gate kept it: the stage level
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,60.0,61.0,2.0,1,1,fused,0",
            TracksCsv.row(1L, 2L, null, tr, d, appLeadTtcS = 2.0, isLead = true, stageTtc = true, stageGated = true),
        )
        // non-lead rows keep the stage values
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,60.0,61.0,2.0,1,0,fused,0",
            TracksCsv.row(1L, 2L, null, tr, d, appLeadTtcS = null, isLead = false, stageTtc = true, stageGated = true),
        )
    }
}
