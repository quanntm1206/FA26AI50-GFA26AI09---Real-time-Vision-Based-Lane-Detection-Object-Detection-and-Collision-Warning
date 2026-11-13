package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class LanesCsvTest {
    @Test
    fun headerHasTheColumns() {
        assertEquals("seq,video_ms,img_w,img_h,n_lanes,lanes", LanesCsv.HEADER)
    }

    @Test
    fun rowEncodesPointsAndLanes() {
        val lanes = listOf(
            listOf(100f to 600f, 110f to 590f),
            listOf(900f to 600f, 890f to 590f),
        )
        assertEquals(
            "5,1234,1280,720,2,100.0:600.0;110.0:590.0|900.0:600.0;890.0:590.0",
            LanesCsv.row(5L, 1234L, 1280, 720, lanes),
        )
    }

    @Test
    fun rowRoundsToOneDecimalAndLeavesVideoMsEmptyWhenNull() {
        assertEquals(
            "1,,640,360,1,10.3:20.7;11.0:19.0",
            LanesCsv.row(1L, null, 640, 360, listOf(listOf(10.26f to 20.74f, 11f to 19f))),
        )
    }

    @Test
    fun rowWithoutLanesHasEmptyLanesField() {
        assertEquals("2,40,640,360,0,", LanesCsv.row(2L, 40L, 640, 360, emptyList()))
    }
}
