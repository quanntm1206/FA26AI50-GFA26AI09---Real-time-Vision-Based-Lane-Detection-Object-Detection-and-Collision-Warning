package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 2 / 4: lane_smooth=v1|v2|v3, lane_curve=off|on. */
class FpsConfigLaneSmoothTest {
    @Test
    fun defaultIsV1() {
        assertEquals("v1", FpsConfig.fromExtras(emptyMap()).laneSmooth)
        assertEquals("v1", FpsConfig().laneSmooth)
    }

    @Test
    fun v2IsParsed() {
        assertEquals("v2", FpsConfig.fromExtras(mapOf("lane_smooth" to "v2")).laneSmooth)
    }

    @Test
    fun v3IsParsed() {
        val c = FpsConfig.fromExtras(mapOf("lane_smooth" to "v3"))
        assertEquals("v3", c.laneSmooth)
        assertEquals(true, c.laneLog)
        assertEquals(true, c.hudInterpolation)
        assertEquals("v3", c.toJson().getString("lane_smooth"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownValueThrows() {
        FpsConfig.fromExtras(mapOf("lane_smooth" to "v4"))
    }

    @Test
    fun laneCurveDefaultsOffAndParses() {
        assertEquals("off", FpsConfig.fromExtras(emptyMap()).laneCurve)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_curve" to "on")).laneCurve)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_curve" to "on")).toJson().getString("lane_curve"))
        assertTrue(FpsConfig.KEYS.contains("lane_curve"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneCurveRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_curve" to "yes")) }

    @Test
    fun toJsonHasLaneSmooth() {
        val j = FpsConfig(laneSmooth = "v2").toJson()
        assertEquals("v2", j.getString("lane_smooth"))
        assertTrue(FpsConfig.KEYS.contains("lane_smooth"))
    }

    @Test
    fun laneLogOffByDefaultOnWithV2OrExplicit() {
        assertEquals(false, FpsConfig.fromExtras(emptyMap()).laneLog)
        assertEquals(true, FpsConfig.fromExtras(mapOf("lane_smooth" to "v2")).laneLog)
        assertEquals(true, FpsConfig.fromExtras(mapOf("lane_log" to "on")).laneLog)
        assertEquals("on", FpsConfig.fromExtras(mapOf("lane_log" to "on")).toJson().getString("lane_log"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneLogRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_log" to "yes")) }

    // ---- amendment 4b: lane_rowfilter (C1), lane_occlusion (O1)

    @Test
    fun laneRowfilterAndOcclusionDefaultOffAndParse() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.laneRowfilter)
        assertEquals("off", d.laneOcclusion)
        assertEquals(false, d.laneRowfilterOn)
        assertEquals(false, d.laneOcclusionOn)
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("lane_rowfilter" to "on", "lane_occlusion" to "on"))
        assertEquals(true, on.laneRowfilterOn)
        assertEquals(true, on.laneOcclusionOn)
        assertEquals("on", on.toJson().getString("lane_rowfilter"))
        assertEquals("on", on.toJson().getString("lane_occlusion"))
        assertEquals("off", d.toJson().getString("lane_rowfilter"))
        assertEquals("off", d.toJson().getString("lane_occlusion"))
    }

    @Test
    fun laneRowfilterAndOcclusionAreIndependentAndKeepLaneSmooth() {
        val c = FpsConfig.fromExtras(mapOf("lane_rowfilter" to "on", "lane_smooth" to "v2"))
        assertEquals(true, c.laneRowfilterOn)
        assertEquals(false, c.laneOcclusionOn)
        assertEquals("v2", c.laneSmooth)
        val o = FpsConfig.fromExtras(mapOf("lane_occlusion" to " on "))
        assertEquals(true, o.laneOcclusionOn)
        assertEquals(false, o.laneRowfilterOn)
        assertEquals("v1", o.laneSmooth)
    }

    @Test
    fun laneRowfilterAndOcclusionKeysAreRegistered() {
        assertTrue(FpsConfig.KEYS.contains("lane_rowfilter"))
        assertTrue(FpsConfig.KEYS.contains("lane_occlusion"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneRowfilterRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_rowfilter" to "yes")) }

    @Test(expected = IllegalArgumentException::class)
    fun laneOcclusionRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_occlusion" to "1")) }

    // ---- amendment 4c: lead_debounce (S1)

    @Test
    fun leadDebounceDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.leadDebounce)
        assertEquals(false, d.leadDebounceOn)
        assertEquals("off", d.toJson().getString("lead_debounce"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("lead_debounce" to " on "))
        assertEquals("on", on.leadDebounce)
        assertEquals(true, on.leadDebounceOn)
        assertEquals("on", on.toJson().getString("lead_debounce"))
        assertTrue(FpsConfig.KEYS.contains("lead_debounce"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
    }

    @Test
    fun leadDebounceOn27ParsesWithBypass27() {
        val c = FpsConfig.fromExtras(mapOf("lead_debounce" to "on27"))
        assertEquals(true, c.leadDebounceOn)
        assertEquals(2.7, c.leadDebounceBypassTtcS, 1e-9)
        assertEquals(2.0, FpsConfig.fromExtras(mapOf("lead_debounce" to "on")).leadDebounceBypassTtcS, 1e-9)
        assertEquals("on27", c.toJson().getString("lead_debounce"))
    }

    @Test
    fun leadDebounceKeepsTheOtherExtras() {
        val c = FpsConfig.fromExtras(mapOf("lead_debounce" to "on", "lane_smooth" to "v3", "box_smooth" to "on"))
        assertEquals(true, c.leadDebounceOn)
        assertEquals("v3", c.laneSmooth)
        assertEquals(true, c.boxSmoothOn)
        assertEquals(false, c.laneOcclusionOn)
    }

    @Test(expected = IllegalArgumentException::class)
    fun leadDebounceRejectsUnknown() { FpsConfig.fromExtras(mapOf("lead_debounce" to "yes")) }

    // ---- amendment 5: ttc_gate (S1c)

    @Test
    fun ttcGateDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.ttcGate)
        assertEquals(false, d.ttcGateOn)
        assertEquals("off", d.toJson().getString("ttc_gate"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("ttc_gate" to " on "))
        assertEquals("on", on.ttcGate)
        assertEquals(true, on.ttcGateOn)
        assertEquals("on", on.toJson().getString("ttc_gate"))
        assertTrue(FpsConfig.KEYS.contains("ttc_gate"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
    }

    @Test
    fun ttcGateIsIndependentOfLeadDebounce() {
        val c = FpsConfig.fromExtras(mapOf("ttc_gate" to "on", "lead_debounce" to "on27", "lane_smooth" to "v3"))
        assertEquals(true, c.ttcGateOn)
        assertEquals(true, c.leadDebounceOn)
        assertEquals("v3", c.laneSmooth)
        val g = FpsConfig.fromExtras(mapOf("ttc_gate" to "on"))
        assertEquals(false, g.leadDebounceOn)
        assertEquals("off", g.leadDebounce)
        assertEquals(false, FpsConfig.fromExtras(mapOf("lead_debounce" to "on")).ttcGateOn)
    }

    @Test(expected = IllegalArgumentException::class)
    fun ttcGateRejectsUnknown() { FpsConfig.fromExtras(mapOf("ttc_gate" to "yes")) }

    // ---- amendment_5c: ttc_gate=on40 (S1d)

    @Test
    fun ttcGateOn40Parses() {
        val c = FpsConfig.fromExtras(mapOf("ttc_gate" to " on40 "))
        assertEquals("on40", c.ttcGate)
        assertEquals(true, c.ttcGateOn)
        assertEquals(true, c.ttcGateOn40)
        assertEquals("on40", c.toJson().getString("ttc_gate"))
        assertTrue(FpsConfig.TTC_GATE.contains("on40"))
    }

    @Test
    fun ttcGateOnIsStillS1cAndOffStaysDefault() {
        val on = FpsConfig.fromExtras(mapOf("ttc_gate" to "on"))
        assertEquals(true, on.ttcGateOn)
        assertEquals(false, on.ttcGateOn40)
        assertEquals("on", on.toJson().getString("ttc_gate"))
        assertEquals(false, FpsConfig.fromExtras(emptyMap()).ttcGateOn40)
        assertEquals(FpsConfig(), FpsConfig.fromExtras(emptyMap()))
    }

    @Test
    fun ttcGateOn40KeepsTheOtherExtras() {
        val c = FpsConfig.fromExtras(mapOf("ttc_gate" to "on40", "lead_debounce" to "on27", "lane_every" to "speed", "lane_every_max" to "3"))
        assertEquals(true, c.ttcGateOn40)
        assertEquals(true, c.leadDebounceOn)
        assertEquals(2.7, c.leadDebounceBypassTtcS, 1e-9)
        assertEquals(3, c.laneEveryMax)
    }

    @Test(expected = IllegalArgumentException::class)
    fun ttcGateRejectsOn45() { FpsConfig.fromExtras(mapOf("ttc_gate" to "on45")) }

    // ---- amendment 5: cutin (CI)

    @Test
    fun cutinDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.cutin)
        assertEquals(false, d.cutinOn)
        assertEquals("off", d.toJson().getString("cutin"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("cutin" to " on "))
        assertEquals("on", on.cutin)
        assertEquals(true, on.cutinOn)
        assertEquals("on", on.toJson().getString("cutin"))
        assertTrue(FpsConfig.KEYS.contains("cutin"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
    }

    @Test
    fun cutinIsIndependentOfTheOtherExtras() {
        val c = FpsConfig.fromExtras(mapOf("cutin" to "on", "ttc_gate" to "on", "lead_debounce" to "on27", "lane_smooth" to "v3"))
        assertEquals(true, c.cutinOn)
        assertEquals(true, c.ttcGateOn)
        assertEquals(true, c.leadDebounceOn)
        assertEquals("v3", c.laneSmooth)
        val g = FpsConfig.fromExtras(mapOf("ttc_gate" to "on"))
        assertEquals(false, g.cutinOn)
        assertEquals(false, FpsConfig.fromExtras(mapOf("cutin" to "on")).ttcGateOn)
    }

    @Test(expected = IllegalArgumentException::class)
    fun cutinRejectsUnknown() { FpsConfig.fromExtras(mapOf("cutin" to "yes")) }

    // ---- amendment 5: lane_window (SD), lane_hud_smooth (HS)

    @Test
    fun laneWindowDefaultsToOneAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals(1, d.laneWindow)
        assertEquals(1, d.toJson().getInt("lane_window"))
        assertEquals(FpsConfig(), d)
        for (w in 1..3) {
            val c = FpsConfig.fromExtras(mapOf("lane_window" to " $w "))
            assertEquals(w, c.laneWindow)
            assertEquals(w, c.toJson().getInt("lane_window"))
        }
        assertTrue(FpsConfig.KEYS.contains("lane_window"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneWindowRejectsFour() { FpsConfig.fromExtras(mapOf("lane_window" to "4")) }

    @Test(expected = IllegalArgumentException::class)
    fun laneWindowRejectsZero() { FpsConfig.fromExtras(mapOf("lane_window" to "0")) }

    @Test(expected = IllegalArgumentException::class)
    fun laneWindowRejectsNonInteger() { FpsConfig.fromExtras(mapOf("lane_window" to "wide")) }

    @Test
    fun laneHudSmoothDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.laneHudSmooth)
        assertEquals(false, d.laneHudSmoothOn)
        assertEquals("off", d.toJson().getString("lane_hud_smooth"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("lane_hud_smooth" to " on "))
        assertEquals("on", on.laneHudSmooth)
        assertEquals(true, on.laneHudSmoothOn)
        assertEquals("on", on.toJson().getString("lane_hud_smooth"))
        assertTrue(FpsConfig.KEYS.contains("lane_hud_smooth"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneHudSmoothRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_hud_smooth" to "yes")) }

    @Test
    fun laneWindowAndHudSmoothAreIndependentOfTheOtherExtras() {
        val c = FpsConfig.fromExtras(
            mapOf("lane_window" to "2", "lane_hud_smooth" to "on", "lane_smooth" to "v2", "cutin" to "on", "box_smooth" to "on"),
        )
        assertEquals(2, c.laneWindow)
        assertEquals(true, c.laneHudSmoothOn)
        assertEquals("v2", c.laneSmooth)
        assertEquals(true, c.cutinOn)
        assertEquals(true, c.boxSmoothOn)
        val w = FpsConfig.fromExtras(mapOf("lane_window" to "3"))
        assertEquals(false, w.laneHudSmoothOn)
        assertEquals("v1", w.laneSmooth)
        val h = FpsConfig.fromExtras(mapOf("lane_hud_smooth" to "on"))
        assertEquals(1, h.laneWindow)
        // HS smooths what the v1 HUD draws as well: no lane_smooth requirement
        assertEquals("v1", h.laneSmooth)
    }

    // ---- amendment 6: lane_vp (VP)

    @Test
    fun laneVpDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.laneVp)
        assertEquals(false, d.laneVpOn)
        assertEquals("off", d.toJson().getString("lane_vp"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("lane_vp" to " on "))
        assertEquals("on", on.laneVp)
        assertEquals(true, on.laneVpOn)
        assertEquals("on", on.toJson().getString("lane_vp"))
        assertTrue(FpsConfig.KEYS.contains("lane_vp"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
        assertEquals(setOf("off", "on"), FpsConfig.LANE_VP)
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneVpRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_vp" to "yes")) }

    @Test
    fun laneVpIsIndependentOfTheOtherLaneExtras() {
        val c = FpsConfig.fromExtras(
            mapOf("lane_vp" to "on", "lane_rowfilter" to "on", "lane_occlusion" to "on", "lane_smooth" to "v3", "lane_hud_smooth" to "on"),
        )
        assertEquals(true, c.laneVpOn)
        assertEquals(true, c.laneRowfilterOn)
        assertEquals(true, c.laneOcclusionOn)
        assertEquals("v3", c.laneSmooth)
        assertEquals(true, c.laneHudSmoothOn)
        val o = FpsConfig.fromExtras(mapOf("lane_occlusion" to "on"))
        assertEquals(false, o.laneVpOn)
        val v = FpsConfig.fromExtras(mapOf("lane_vp" to "on"))
        assertEquals(false, v.laneOcclusionOn)
        assertEquals("v1", v.laneSmooth)
        assertEquals(false, v.laneLog)             // lane_vp does not switch lanes.csv on
    }

    // ---- amendment 6: lane_virtual (VL)

    @Test
    fun laneVirtualDefaultsOffAndParses() {
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("off", d.laneVirtual)
        assertEquals(false, d.laneVirtualOn)
        assertEquals(false, d.laneVpFilterOn)
        assertEquals("off", d.toJson().getString("lane_virtual"))
        assertEquals(FpsConfig(), d)
        val on = FpsConfig.fromExtras(mapOf("lane_virtual" to " on "))
        assertEquals("on", on.laneVirtual)
        assertEquals(true, on.laneVirtualOn)
        assertEquals("on", on.toJson().getString("lane_virtual"))
        assertTrue(FpsConfig.KEYS.contains("lane_virtual"))
        assertEquals(FpsConfig.KEYS.size, FpsConfig.KEYS.toSet().size)
        assertEquals(setOf("off", "on"), FpsConfig.LANE_VIRTUAL)
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneVirtualRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_virtual" to "yes")) }

    @Test
    fun laneVirtualIsAFallbackOnTopOfTheVpFilterAndLeavesTheOtherExtrasAlone() {
        val v = FpsConfig.fromExtras(mapOf("lane_virtual" to "on"))
        assertEquals(false, v.laneVpOn)                    // the lane_vp extra itself stays as given ...
        assertEquals("off", v.toJson().getString("lane_vp"))
        assertEquals(true, v.laneVpFilterOn)               // ... VL = VP + the fallback, so the filter runs
        assertEquals(false, v.laneLog)
        assertEquals("v1", v.laneSmooth)
        val both = FpsConfig.fromExtras(mapOf("lane_vp" to "on", "lane_virtual" to "on", "lane_smooth" to "v2"))
        assertEquals(true, both.laneVpOn)
        assertEquals(true, both.laneVirtualOn)
        assertEquals("v2", both.laneSmooth)
        val vpOnly = FpsConfig.fromExtras(mapOf("lane_vp" to "on"))
        assertEquals(false, vpOnly.laneVirtualOn)
        assertEquals(true, vpOnly.laneVpFilterOn)
    }

    // ---- amendment 6: lanes.csv vp_x / vp_y columns (LanesCsv, LaneLog)

    @Test
    fun lanesCsvVpHeaderAndRowAppendTwoTrailingColumnsAndLeaveTheOldFormAlone() {
        assertEquals("seq,video_ms,img_w,img_h,n_lanes,lanes", LanesCsv.HEADER)
        assertEquals("seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y", LanesCsv.HEADER_VP)
        val lanes = listOf(listOf(100f to 600f, 110f to 590f))
        val old = LanesCsv.row(5L, 1234L, 1280, 720, lanes)
        assertEquals("$old,640.0,321.5", LanesCsv.rowVp(5L, 1234L, 1280, 720, lanes, 640.04f, 321.46f))
        assertEquals("$old,,", LanesCsv.rowVp(5L, 1234L, 1280, 720, lanes, null, null))
        assertEquals("2,40,640,360,0,,500.0,162.0", LanesCsv.rowVp(2L, 40L, 640, 360, emptyList(), 500f, 162f))
    }

    @Test
    fun laneLogWritesTheVpHeaderOnceAndOneRowPerNewSeq() {
        val dir = java.nio.file.Files.createTempDirectory("lanelog").toFile()
        try {
            val log = LaneLog(dir)
            log.row(0L) { "never" }
            log.row(1L) { "row1" }
            log.row(1L) { "again" }
            log.row(2L) { "row2" }
            log.close()
            assertEquals(listOf(LanesCsv.HEADER_VP, "row1", "row2"), java.io.File(dir, "lanes.csv").readLines())
        } finally {
            dir.deleteRecursively()
        }
    }
}