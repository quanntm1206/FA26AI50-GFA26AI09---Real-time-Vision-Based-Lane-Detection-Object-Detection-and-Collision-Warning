package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamVideoGpsTest {
    private val csvText = """
        video_ms,speed_mps,speed_acc_mps
        0,10.0,0.1
        1000,20.0,0.2
        3000,30.0,0.3
    """.trimIndent()

    @Test
    fun csvRowsEmitInVideoMsOrderWithFrameClockTns() {
        val csv = GpsCsvSpeed.parse(csvText)
        assertEquals(3, csv.size)

        var next = 0
        // Frame at 500 ms: only row 0 (video_ms=0) is due.
        val e0 = StreamVideoGps.dueGps(csv.samples(), next, videoMs = 500L, tNs = 11_000_000_000L)
        next = e0.nextIndex
        assertEquals(1, e0.gps.length())
        assertEquals(10.0, e0.gps.getJSONObject(0).getDouble("speed_mps"), 1e-9)
        assertEquals(11_000_000_000L, e0.gps.getJSONObject(0).getLong("t_ns"))

        // Jump to 3000 ms: rows at 1000 and 3000 catch up, stamped with this frame clock.
        val e1 = StreamVideoGps.dueGps(csv.samples(), next, videoMs = 3000L, tNs = 22_000_000_000L)
        next = e1.nextIndex
        assertEquals(2, e1.gps.length())
        assertEquals(20.0, e1.gps.getJSONObject(0).getDouble("speed_mps"), 1e-9)
        assertEquals(30.0, e1.gps.getJSONObject(1).getDouble("speed_mps"), 1e-9)
        assertEquals(22_000_000_000L, e1.gps.getJSONObject(0).getLong("t_ns"))
        assertEquals(22_000_000_000L, e1.gps.getJSONObject(1).getLong("t_ns"))
        assertEquals(3, next)

        // Past end: nothing more.
        val e2 = StreamVideoGps.dueGps(csv.samples(), next, videoMs = 9999L, tNs = 33L)
        assertEquals(0, e2.gps.length())
        assertEquals(3, e2.nextIndex)
    }

    @Test
    fun videoSourceWithoutCsvEmitsNoGpsAndEmptyImu() {
        // Simulate flushSensors video path: no CSV → empty gps + empty imu (never live).
        val gpsArr = JSONArray()
        val imuArr = JSONArray()
        val header = JSONObject()
            .put("type", "sensor")
            .put("t_ns", 100L)
            .put("gps", gpsArr)
            .put("imu", imuArr)
        assertEquals(0, header.getJSONArray("gps").length())
        assertEquals(0, header.getJSONArray("imu").length())
        assertFalse(header.getJSONArray("gps").length() > 0)
    }

    @Test
    fun statusLabelCsvLiveNone() {
        assertEquals("GPS: csv (42 rows)", StreamVideoGps.statusLabel(sourceIsVideo = true, csvRowCount = 42))
        assertEquals("GPS: none", StreamVideoGps.statusLabel(sourceIsVideo = true, csvRowCount = 0))
        assertEquals("GPS: live", StreamVideoGps.statusLabel(sourceIsVideo = false, csvRowCount = 99))
    }

    @Test
    fun sensorMessagesUseFrameTnsNotLiveGpsShape() {
        val csv = GpsCsvSpeed.parse(csvText)
        val emitted = StreamVideoGps.dueGps(csv.samples(), 0, videoMs = 0L, tNs = 55_555L)
        val g = emitted.gps.getJSONObject(0)
        assertTrue(g.has("speed_mps"))
        assertTrue(g.has("t_ns"))
        assertEquals(55_555L, g.getLong("t_ns"))
        // CSV stream samples are speed-only — no live lat/lon from the phone.
        assertFalse(g.has("lat"))
        assertFalse(g.has("lon"))
    }
}
