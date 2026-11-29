package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RunSummaryTest {
    private val mHeader = "t_ns,frame_id,det_ms,lane_ms,total_ms,speed_mps,range_m,state,ttc_s,vt_label,vt_conf,vt_ms," +
        "mark_left,mark_right,margin_left_m,margin_right_m,lane_state,lane_event,mark_ms,lane_events_ms,video_ms"
    private val tHeader = "t_ns,thermal_status,battery_temp_c,battery_level,fps_cap,headroom,lane_every_nth,current_now,voltage_mv,power_mw"

    /** n frames evenly over [0, durS) s; every 2nd frame has a lane result and an ego lane; frame 10 has two lane events. */
    private fun metrics(n: Int, durS: Double): String {
        val rows = (0 until n).map { i ->
            val t = (i * durS / n * 1e9).toLong()
            val lane = if (i % 2 == 0) "300" else "0"
            val ego = if (i % 2 == 0) "0.4,0.5" else ","
            val ev = if (i == 10) "LANE_CHANGE_LEFT|CROSSING_LEFT" else ""
            "$t,$i,${50 + i % 10},$lane,${100 + i % 10},,,SAFE,,,,0,,,$ego,,$ev,0,0,"
        }
        return (listOf(mHeader) + rows).joinToString("\n")
    }

    @Test
    fun fpsIsCountedInMinutes5To20AndPercentilesOverAllFrames() {
        // 1200 s, 9600 frames -> 8 fps; window 300..1200 s holds 7200 frames -> 8.0 fps
        val thermal = listOf(tHeader, "0,NONE,30.0,100,8.0,0.5,1,,,", "400000000000,MODERATE,36.0,95,3.0,0.7,2,,,",
            "900000000000,SEVERE,40.0,90,0.0,0.9,2,,,", "1200000000000,SEVERE,41.0,88,0.0,0.9,2,,,").joinToString("\n")
        val s = RunSummary.summarize(metrics(9600, 1200.0), thermal, laneBackend = "gpu", detectorBackend = "gpu_tuned")
        assertEquals(8.0, s.getDouble("fps_5_20min"), 0.01)
        assertEquals(9600, s.getInt("frames"))
        assertEquals(54.5, s.getJSONObject("det_ms").getDouble("p50"), 1e-9)
        assertEquals(300.0, s.getJSONObject("lane_ms").getDouble("p50"), 1e-9)   // only frames with a lane result
        assertEquals(0.5, s.getDouble("ego_lane_frac"), 1e-9)
        assertEquals(2, s.getInt("lane_events"))
        assertEquals(400.0, s.getDouble("t_moderate_s"), 1e-9)
        assertEquals(900.0, s.getDouble("t_severe_s"), 1e-9)
        assertEquals(0.6, s.getDouble("battery_pct_per_min"), 1e-9)   // 100 -> 88 over 20 min
        assertEquals(41.0, s.getDouble("battery_temp_max_c"), 1e-9)
        assertEquals("gpu", s.getString("lane_backend"))
    }

    @Test
    fun shortRunHasNoWindowFpsButHasOverallFps() {
        val s = RunSummary.summarize(metrics(100, 10.0), "$tHeader\n0,NONE,30.0,80,8.0,0.5,1,,,", null, null)
        assertTrue(s.isNull("fps_5_20min"))
        assertEquals(10.0, s.getDouble("fps_all"), 0.2)
        assertTrue(s.isNull("t_moderate_s"))
        assertTrue(s.isNull("lane_backend"))
    }
}
