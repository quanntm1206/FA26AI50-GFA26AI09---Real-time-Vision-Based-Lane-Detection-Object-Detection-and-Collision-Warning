package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 6 (VL): lane_virtual display fallback: > 300 ms without a plausible ego pair, >= 200 ms back, 300 ms fade. */
class VirtualFallbackTest {
    private val eps = 1e-6f

    @Test
    fun constantsAreTheRegisteredOnes() {
        val f = VirtualFallback()
        assertEquals(300L, f.lostMs)
        assertEquals(200L, f.backMs)
        assertEquals(300L, f.fadeMs)
    }

    @Test
    fun aPlausibleEgoPairNeverShowsTheVirtualLane() {
        val f = VirtualFallback()
        for (t in 0L..5000L step 33L) assertEquals(0f, f.update(t, true), eps)
        assertFalse(f.isShown)
    }

    @Test
    fun noEgoPairForMoreThan300msShowsItButExactly300msDoesNot() {
        val f = VirtualFallback()
        assertEquals(0f, f.update(100L, false), eps)        // loss starts
        assertEquals(0f, f.update(250L, false), eps)
        assertEquals(0f, f.update(400L, false), eps)        // exactly 300 ms: not yet
        assertFalse(f.isShown)
        assertEquals(1f, f.update(401L, false), eps)        // 301 ms
        assertTrue(f.isShown)
        assertEquals(1f, f.update(900L, false), eps)
    }

    @Test
    fun aShortLossIsForgottenAndTheCountRestartsOnTheNextLoss() {
        val f = VirtualFallback()
        f.update(0L, false)
        assertEquals(0f, f.update(250L, false), eps)
        assertEquals(0f, f.update(260L, true), eps)         // back before 300 ms
        f.update(300L, false)                               // a new loss starts at 300
        assertEquals(0f, f.update(600L, false), eps)        // 300 ms since 300: not yet
        assertEquals(1f, f.update(601L, false), eps)
    }

    @Test
    fun backFor200msFadesOverThreeHundredMilliseconds() {
        val f = showing()
        assertEquals(1f, f.update(1000L, true), eps)        // back; waiting for 200 ms
        assertEquals(1f, f.update(1199L, true), eps)        // 199 ms
        assertEquals(1f, f.update(1200L, true), eps)        // 200 ms: the fade starts at alpha 1
        assertEquals(0.5f, f.update(1350L, true), eps)
        assertEquals(1f / 3f, f.update(1400L, true), eps)
        assertTrue(f.isShown)
        assertEquals(0f, f.update(1500L, true), eps)        // 300 ms of fade: gone
        assertFalse(f.isShown)
        assertEquals(0f, f.update(1600L, true), eps)
    }

    @Test
    fun aLossWhileWaitingForTheBackTimeRestartsTheWait() {
        val f = showing()
        f.update(1000L, true)
        f.update(1150L, true)
        assertEquals(1f, f.update(1160L, false), eps)       // lost again: the 150 ms are void
        f.update(1170L, true)                               // back from 1170
        assertEquals(1f, f.update(1369L, true), eps)        // 199 ms
        assertEquals(1f, f.update(1370L, true), eps)        // 200 ms: fade starts
        assertEquals(0.5f, f.update(1520L, true), eps)
    }

    @Test
    fun aLossDuringTheFadeSnapsBackToFullAndNeedsAnother200ms() {
        val f = showing()
        f.update(1000L, true)
        f.update(1200L, true)
        assertEquals(0.5f, f.update(1350L, true), eps)
        assertEquals(1f, f.update(1360L, false), eps)       // lost again: fully shown at once
        assertTrue(f.isShown)
        f.update(1400L, true)
        assertEquals(1f, f.update(1599L, true), eps)
        assertEquals(1f, f.update(1600L, true), eps)        // second fade starts
        assertEquals(0f, f.update(1900L, true), eps)
    }

    @Test
    fun afterTheFadeANewLossNeedsMoreThan300msAgain() {
        val f = showing()
        f.update(1000L, true)
        f.update(1200L, true)
        assertEquals(0f, f.update(1500L, true), eps)
        assertEquals(0f, f.update(1600L, false), eps)
        assertEquals(0f, f.update(1900L, false), eps)
        assertEquals(1f, f.update(1901L, false), eps)
    }

    @Test
    fun resetHidesIt() {
        val f = showing()
        f.reset()
        assertFalse(f.isShown)
        assertEquals(0f, f.update(5000L, true), eps)
    }

    @Test
    fun frameCadenceOf50msShowsAtTheFirstFrameMoreThan300msAfterTheLoss() {
        val f = VirtualFallback()
        var firstShown = -1L
        for (t in 0L..2000L step 50L) {
            val a = f.update(t, t < 1000L || t > 1800L)     // no ego pair from t = 1000 to 1800
            if (a > 0f && firstShown < 0L) firstShown = t
        }
        assertEquals(1350L, firstShown)
    }

    /** A fallback that has been showing since t = 401 (loss from 100). */
    private fun showing(): VirtualFallback {
        val f = VirtualFallback()
        f.update(100L, false)
        f.update(401L, false)
        assertTrue(f.isShown)
        return f
    }
}
