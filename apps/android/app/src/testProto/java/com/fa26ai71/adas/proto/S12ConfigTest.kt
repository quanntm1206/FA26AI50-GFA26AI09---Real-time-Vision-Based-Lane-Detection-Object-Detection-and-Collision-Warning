package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/** amendment 59 (S12): run config value, gps_csv position columns, events row and the tracks.csv level of a blocked onset. */
class S12ConfigTest {
    @Test
    fun onsetGateAcceptsS12AndStaysOffByDefault() {
        assertEquals("off", RunConfig().onsetGate)
        assertEquals("off", RunConfig.fromExtras(emptyMap()).onsetGate)
        assertEquals("s12", RunConfig.fromExtras(mapOf("onset_gate" to "s12")).onsetGate)
        assertEquals("s12", RunConfig(onsetGate = "s12").toJson().getString("onset_gate"))
        assertFalse(RunConfig().toJson().has("onset_gate"))
        assertEquals("s9", RunConfig.fromExtras(mapOf("onset_gate" to "s9")).onsetGate)
        try { RunConfig.fromExtras(mapOf("onset_gate" to "s9,s12")); fail("s9,s12 accepted") } catch (_: IllegalArgumentException) {}
        try { RunConfig.fromExtras(mapOf("onset_gate" to "s13")); fail("s13 accepted") } catch (_: IllegalArgumentException) {}
    }

    @Test
    fun gpsCsvReadsPositionColumnsWhenPresent() {
        val csv = GpsCsvSpeed.parse(
            "elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms\n" +
                "1,2,10.5889193,107.0550580,11.7,3.8,0.36,0.12,178.7,2.0,579\n" +
                "1,2,10.5889147,107.0550581,11.6,3.8,7.5,0.09,,2.7,1579\n",
        )
        val f = csv.roadFixes()
        assertEquals(2, f.size)
        assertEquals(RoadFix(579.0, 10.5889193, 107.0550580, 178.7, 0.36), f[0])
        assertNull(f[1].bearingDeg)
        assertEquals(7.5, csv.at(1579.0)!!.speedMps, 0.0)
    }

    @Test
    fun gpsCsvWithoutPositionColumnsHasNoRoadFixes() {
        val csv = GpsCsvSpeed.parse("video_ms,speed_mps,speed_acc_mps\n0,5.0,0.1\n1000,6.0,0.1\n")
        assertEquals(2, csv.size)
        assertTrue(csv.roadFixes().isEmpty())
        assertNull(csv.samples()[0].lat)
    }

    @Test
    fun blockedEventRow() {
        val row = WarningEvents.s12BlockRow(123L, S12Block(7, 14.25, -0.1234, 4242L))
        assertEquals(WarningEvents.KIND_S12_BLOCK, row.kind)
        assertEquals("S12_BLOCK", row.kind)
        assertEquals("track=7;closing=14.250;vlat=-0.123;way=4242", row.detail)
        assertFalse(row.detail.contains(","))        // events.csv has three columns
    }

    @Test
    fun blockedLeadRowLogsLevelZero() {
        val tr = Track(id = 7, box = DetBox(10.5f, 20.25f, 110.5f, 90.75f, 0.875f, 2, "car"), age = 3, hits = 3, rangeM = 20.0)
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,20.0,,1.4,2,1,,0",
            TracksCsv.row(1L, 2L, null, tr, null, appLeadTtcS = 1.4, isLead = true),
        )
        assertEquals(
            "1,2,,7,car,0.875,10.5,20.25,110.5,90.75,20.0,,1.4,0,1,,0",
            TracksCsv.row(1L, 2L, null, tr, null, appLeadTtcS = 1.4, isLead = true, onsetBlocked = true),
        )
    }
}
