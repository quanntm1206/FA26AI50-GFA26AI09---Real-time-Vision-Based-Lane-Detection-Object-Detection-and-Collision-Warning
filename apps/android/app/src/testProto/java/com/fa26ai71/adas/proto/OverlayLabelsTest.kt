package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayLabelsTest {
    @Test
    fun filtersVehiclesAndOptionalTraffic() {
        assertTrue(OverlayLabels.shouldDraw("car", false))
        assertTrue(OverlayLabels.shouldDraw("pedestrian", false))
        assertFalse(OverlayLabels.shouldDraw("traffic light", false))
        assertTrue(OverlayLabels.shouldDraw("traffic light", true))
        assertFalse(OverlayLabels.shouldDraw("train", true))
    }

    @Test
    fun labelFormatUsesHashAndSigma() {
        val s = OverlayLabels.formatTrackLabel("car", 86, 12.9, 2.4)
        assertTrue(s.contains("car #86"))
        assertTrue(s.contains("12.9"))
        assertTrue(s.contains("2.4"))
        assertTrue(!s.contains("HELD"))
        val held = OverlayLabels.formatTrackLabel("car", 86, 12.9, 2.4, held = true)
        assertTrue(held.endsWith("HELD"))
    }

    @Test
    fun hudNoSpeedNoLeadAndTtcCap() {
        val no = OverlayLabels.formatHud("UNKNOWN", null, null, null, null, null, 86.2)
        assertTrue(no.contains("NO SPEED"))
        assertTrue(no.contains("NO LEAD"))
        assertFalse(no.contains("TTC"))
        assertFalse(no.contains("req="))

        val ok = OverlayLabels.formatHud("SAFE", 40.0, "SIM", 12.0, 20.0, 8.0, 5.5)
        assertTrue(ok.contains("40 km/h SIM"))
        assertTrue(ok.contains("req=12.0m"))
        assertTrue(ok.contains("TTC=5.5s"))

        assertNull(OverlayLabels.displayTtc(86.2))
        assertNull(OverlayLabels.displayTtc(0.0))
        assertEquals(5.5, OverlayLabels.displayTtc(5.5)!!, 1e-9)
    }

    @Test
    fun gapWordingFollowsAddendumC() {
        fun label(state: String, kmh: Double?) = OverlayLabels.gapLabel(state, kmh)
        assertEquals("QUEUE", label("TOO_CLOSE", 5.0))
        assertEquals("GAP < 2 s", label("TOO_CLOSE", 15.0))
        assertEquals("GAP < 2 s", label("TOO_CLOSE", 59.9))
        assertEquals("GAP < LEGAL", label("TOO_CLOSE", 60.0))
        assertEquals("NO ACTIVE WARNING", label("SAFE", 40.0))
        assertEquals("NO GAP CHECK", label("UNKNOWN", null))
        assertEquals("UNCERTAIN", label("UNCERTAIN", 40.0))
        assertEquals(OverlayLabels.GapTone.QUEUE, OverlayLabels.gapTone("TOO_CLOSE", 14.9))
        assertEquals(OverlayLabels.GapTone.CLOSE, OverlayLabels.gapTone("TOO_CLOSE", 15.0))
        val hud = OverlayLabels.formatHud("TOO_CLOSE", 5.0, "GPS", 2.8, 2.7, -0.1, null)
        assertTrue(hud.startsWith("QUEUE  5 km/h GPS"))
        assertFalse(hud.contains("TOO_CLOSE"))
    }

    @Test
    fun staggerSeparatesOverlappingLabels() {
        val y = floatArrayOf(100f, 105f)
        val left = floatArrayOf(10f, 20f)
        val right = floatArrayOf(50f, 60f)
        val out = OverlayLabels.staggerYs(y, left, right, minGap = 28f)
        assertEquals(100f, out[0], 1e-3f)
        assertEquals(128f, out[1], 1e-3f)
    }
}
