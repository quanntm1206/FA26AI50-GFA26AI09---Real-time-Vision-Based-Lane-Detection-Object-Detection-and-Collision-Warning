package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 4 (B1): display-only 1 Euro filter on the tracker boxes, 3 frames of kept boxes. */
class BoxSmootherTest {
    private val dt = 1.0 / 14.0

    private fun box(cx: Float, cy: Float = 300f, w: Float = 80f, h: Float = 60f) =
        DetBox(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f, 0.9f, 2, "car")

    private fun track(id: Int, b: DetBox, rangeM: Double? = null) = Track(id, b, age = 0, hits = 1, rangeM = rangeM)

    private fun assertBox(e: DetBox, a: DetBox, tol: Float = 1e-3f) {
        assertEquals(e.x1, a.x1, tol); assertEquals(e.y1, a.y1, tol)
        assertEquals(e.x2, a.x2, tol); assertEquals(e.y2, a.y2, tol)
    }

    @Test
    fun namedConstantsAreTheRegisteredValues() {
        assertEquals(1.0, BoxSmoother.MIN_CUTOFF_HZ, 0.0)
        assertEquals(0.007, BoxSmoother.BETA, 0.0)
        assertEquals(1.0, BoxSmoother.D_CUTOFF_HZ, 0.0)
        assertEquals(3, BoxSmoother.MAX_MISSED_FRAMES)
        assertEquals(0.5f, BoxSmoother.MISSED_ALPHA, 0f)
    }

    @Test
    fun constantBoxStaysConstant() {
        val s = BoxSmoother()
        val b = box(300f)
        for (k in 0 until 100) {
            val out = s.update(listOf(track(1, b)), k * dt)
            assertEquals(1, out.size)
            assertEquals(1f, out[0].alpha, 0f)
            assertEquals(0, out[0].missedFrames)
            assertBox(b, out[0].track.box)
        }
    }

    @Test
    fun firstSampleIsDrawnAsDetected() {
        val b = box(123.5f, 77.25f, 41f, 29f)
        assertBox(b, BoxSmoother().update(listOf(track(5, b)), 12.0)[0].track.box)
    }

    @Test
    fun stepInputConverges() {
        val s = BoxSmoother()
        for (k in 0 until 20) s.update(listOf(track(1, box(300f))), k * dt)
        val cx = ArrayList<Float>()
        for (k in 20 until 80) cx += s.update(listOf(track(1, box(400f))), k * dt)[0].track.box.cx
        assertTrue("first step frame is smoothed, not the raw jump", cx[0] > 301f && cx[0] < 399f)
        // by hand: dx = 1400 px/s, dx_hat = 0.3098 x 1400 = 433.7, cutoff = 1 + 0.007 x 433.7 = 4.036 Hz, alpha = 0.6443 -> 300 + 64.43
        // (the same number is asserted in tests/phone/test_box_flicker.py for the Python mirror)
        assertEquals(364.43f, cx[0], 0.05f)
        for (i in 1 until cx.size) assertTrue("monotone at $i", cx[i] >= cx[i - 1])
        assertEquals(400f, cx[9], 1.0f)          // about 0.2 px off after 10 frames
        assertEquals(400f, cx.last(), 0.01f)
        assertTrue(cx.all { it <= 400.001f })
    }

    @Test
    fun sizeAndSecondAxisAreFilteredToo() {
        val s = BoxSmoother()
        for (k in 0 until 20) s.update(listOf(track(1, box(300f, 300f, 80f, 60f))), k * dt)
        val out = s.update(listOf(track(1, box(300f, 340f, 120f, 90f))), 20 * dt)[0].track.box
        assertTrue(out.cy > 301f && out.cy < 339f)
        assertTrue(out.w > 81f && out.w < 119f)
        assertTrue(out.h > 61f && out.h < 89f)
        assertEquals(300f, out.cx, 1e-3f)
    }

    @Test
    fun missingTrackIsKeptThreeFramesThenDropped() {
        val s = BoxSmoother()
        var last: DetBox? = null
        for (k in 0 until 5) last = s.update(listOf(track(7, box(300f + 4f * k), rangeM = 20.0)), k * dt)[0].track.box
        for (miss in 1..3) {
            val out = s.update(emptyList(), (4 + miss) * dt)
            assertEquals("kept at miss $miss", 1, out.size)
            assertEquals(7, out[0].track.id)
            assertEquals(BoxSmoother.MISSED_ALPHA, out[0].alpha, 0f)
            assertEquals(miss, out[0].missedFrames)
            assertBox(last!!, out[0].track.box, 0f)        // drawn from the last smoothed box, not moved
            assertEquals(20.0, out[0].track.rangeM!!, 0.0) // label data of the last frame it was seen
        }
        assertTrue("dropped at the 4th missed frame", s.update(emptyList(), 8 * dt).isEmpty())
        assertTrue(s.update(emptyList(), 9 * dt).isEmpty())
    }

    @Test
    fun trackThatReturnsWithinThreeFramesContinuesItsFilter() {
        val s = BoxSmoother()
        for (k in 0 until 5) s.update(listOf(track(7, box(300f))), k * dt)
        s.update(emptyList(), 5 * dt)
        s.update(emptyList(), 6 * dt)
        val back = s.update(listOf(track(7, box(400f))), 7 * dt)
        assertEquals(1, back.size)
        assertEquals(1f, back[0].alpha, 0f)
        assertEquals(0, back[0].missedFrames)
        val cx = back[0].track.box.cx
        assertTrue("filtered, not the raw 400", cx > 301f && cx < 399f)
    }

    @Test
    fun trackThatReturnsAfterTheDropStartsFresh() {
        val s = BoxSmoother()
        for (k in 0 until 5) s.update(listOf(track(7, box(300f))), k * dt)
        for (k in 5 until 9) s.update(emptyList(), k * dt)
        val back = s.update(listOf(track(7, box(400f))), 9 * dt)
        assertBox(box(400f), back[0].track.box)
    }

    @Test
    fun missedBoxesComeAfterTheDetectedOnesAndTracksAreIndependent() {
        val s = BoxSmoother()
        for (k in 0 until 10) s.update(listOf(track(1, box(100f)), track(2, box(500f))), k * dt)
        val out = s.update(listOf(track(2, box(600f))), 10 * dt)
        assertEquals(listOf(2, 1), out.map { it.track.id })
        assertEquals(1f, out[0].alpha, 0f)
        assertEquals(BoxSmoother.MISSED_ALPHA, out[1].alpha, 0f)
        assertTrue(out[0].track.box.cx in 501f..599f)
        assertBox(box(100f), out[1].track.box)
    }

    @Test
    fun cutoffFollowsTheSpeed() {
        val still = OneEuroFilter()
        val fast = OneEuroFilter()
        for (k in 0 until 40) {
            still.filter(100.0, k * dt)
            fast.filter(100.0 + 50.0 * k, k * dt)          // 700 px/s
        }
        assertEquals(BoxSmoother.MIN_CUTOFF_HZ, still.lastCutoffHz, 1e-12)
        assertTrue("cutoff ${fast.lastCutoffHz}", fast.lastCutoffHz > 4.0)
        assertTrue(fast.lastCutoffHz <= BoxSmoother.MIN_CUTOFF_HZ + BoxSmoother.BETA * 700.0 + 1e-9)
    }

    @Test
    fun speedAdaptiveCutoffCutsTheLagOfFastMotion() {
        fun lagAtEnd(beta: Double): Double {
            val s = BoxSmoother(beta = beta)
            var raw = 0f
            var shown = 0f
            for (k in 0 until 120) {
                raw = 100f + 50f * k                       // 700 px/s
                shown = s.update(listOf(track(1, box(raw))), k * dt)[0].track.box.cx
            }
            return (raw - shown).toDouble()
        }
        val fixed = lagAtEnd(0.0)          // plain low-pass at 1 Hz: (1 - a) / a x 50 px = about 111 px
        val adaptive = lagAtEnd(BoxSmoother.BETA)
        assertTrue("fixed lag $fixed", fixed > 100.0)
        assertTrue("adaptive lag $adaptive", adaptive > 0.0 && adaptive < 0.5 * fixed)
    }

    @Test
    fun jitterIsSmoothedWhenStill() {
        val s = BoxSmoother()
        var maxRawDev = 0f
        var maxShownDev = 0f
        for (k in 0 until 200) {
            val raw = 300f + if (k % 2 == 0) 3f else -3f   // +-3 px alternating, 14 fps
            val shown = s.update(listOf(track(1, box(raw))), k * dt)[0].track.box.cx
            if (k >= 20) {
                maxRawDev = maxOf(maxRawDev, kotlin.math.abs(raw - 300f))
                maxShownDev = maxOf(maxShownDev, kotlin.math.abs(shown - 300f))
            }
        }
        assertTrue("shown ${maxShownDev}px vs raw ${maxRawDev}px", maxShownDev < 0.6f * maxRawDev)
    }

    @Test
    fun timeComesFromTheFrameTimestamps() {
        fun firstStepOut(spacingS: Double): Float {
            val s = BoxSmoother()
            for (k in 0 until 5) s.update(listOf(track(1, box(300f))), k * spacingS)
            return s.update(listOf(track(1, box(400f))), 5 * spacingS)[0].track.box.cx
        }
        // a long gap lets the filter follow the new position almost fully, a short one keeps it near the old
        assertTrue(firstStepOut(1.0) > firstStepOut(dt) + 10f)
    }

    @Test
    fun repeatedOrBackwardTimestampDoesNotChangeOrBreakTheBox() {
        val s = BoxSmoother()
        for (k in 0 until 5) s.update(listOf(track(1, box(300f))), k * dt)
        val a = s.update(listOf(track(1, box(310f))), 5 * dt)[0].track.box
        val same = s.update(listOf(track(1, box(500f))), 5 * dt)[0].track.box
        val back = s.update(listOf(track(1, box(500f))), 4 * dt)[0].track.box
        assertBox(a, same)
        assertBox(a, back)
        assertFalse(a.cx.isNaN())
    }

    @Test
    fun resetForgetsEverything() {
        val s = BoxSmoother()
        for (k in 0 until 5) s.update(listOf(track(1, box(300f))), k * dt)
        s.reset()
        assertTrue(s.update(emptyList(), 5 * dt).isEmpty())
        assertBox(box(450f), s.update(listOf(track(1, box(450f))), 6 * dt)[0].track.box)
    }
}
