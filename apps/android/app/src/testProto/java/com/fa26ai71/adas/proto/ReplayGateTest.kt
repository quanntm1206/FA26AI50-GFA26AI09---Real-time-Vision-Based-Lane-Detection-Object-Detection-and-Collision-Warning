package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ReplayGateTest {
    @Test
    fun convertsOnlyWhenTheCapWindowOpensBeforeTheConversionEnds() {
        // cap 8 FPS -> window opens 125 ms after the last inference; conversion ~32 ms
        assertFalse(ReplayGate.want(nowMs = 1080, lastInferAtMs = 1000, capFps = 8.0, convertEstMs = 32.0, slotEmpty = true))
        assertTrue(ReplayGate.want(nowMs = 1093, lastInferAtMs = 1000, capFps = 8.0, convertEstMs = 32.0, slotEmpty = true))
        assertTrue(ReplayGate.want(nowMs = 1200, lastInferAtMs = 1000, capFps = 8.0, convertEstMs = 32.0, slotEmpty = true))
    }

    @Test
    fun uncappedConvertsWheneverTheSlotIsEmpty() {
        assertTrue(ReplayGate.want(1000, 999, 0.0, 32.0, true))
        assertFalse(ReplayGate.want(1000, 0, 0.0, 32.0, slotEmpty = false))
    }

    @Test
    fun fullSlotNeverConverts() {
        assertFalse(ReplayGate.want(5000, 0, 8.0, 32.0, slotEmpty = false))
    }

    @Test
    fun slotKeepsOnlyTheNewestFrame() {
        val s = ReplaySlot<String>()
        assertTrue(s.isEmpty())
        assertNull(s.offer("a"))
        assertEquals("a", s.offer("b"))      // replaced, returned for recycling / counting
        assertEquals("b", s.take())
        assertNull(s.take())
        assertTrue(s.isEmpty())
    }

    @Test
    fun emaSeedsWithTheFirstSample() {
        assertEquals(32.0, ReplayGate.ema(Double.NaN, 32.0), 0.0)
        assertEquals(33.0, ReplayGate.ema(32.0, 42.0), 1e-9)
    }
}
