package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/** amendment 49: online calibration on synthetic lanes (known vanishing point and lane width -> known cx, v0, camera height). */
class OnlineCalibTest {
    private val w = 1920
    private val h = 1080
    private val crop = 0.17

    // crop of 1920 x 1080: ch = 690, top = 183, lt = 183 + 316 = 499, ego-pair row v = 499 + 0.85 * (873 - 499) = 816.9
    private val row = 816.9

    /** Two lane lines through the vanishing point ([vx], [vy]) with slope [a] px per row: width at row y = 2 a (y - vy). */
    private fun lanes(vx: Float, vy: Float, a: Float): List<List<Pair<Float, Float>>> {
        val ys = (500..880 step 10).map { it.toFloat() }
        return listOf(ys.map { (vx - a * (it - vy)) to it }, ys.map { (vx + a * (it - vy)) to it })
    }

    @Test
    fun knownVpAndWidthGiveKnownCalibration() {
        val c = OnlineCalib()
        repeat(OnlineCalib.MIN_FRAMES - 1) { c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop) }
        assertNull(c.cx); assertNull(c.v0); assertNull(c.camH)
        c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop)
        assertEquals(1000.0, c.cx!!, 1e-6)
        assertEquals(480.0, c.v0!!, 1e-6)
        // W = 2 * 0.6 * (816.9 - 480), H = 3.5 * (v - v0) / W = 3.5 / 1.2
        assertEquals(3.5 / 1.2, c.camH!!, 5e-3)
        assertEquals(OnlineCalib.MIN_FRAMES, c.pairFrames)
    }

    @Test
    fun outliersOutsideTheBandDoNotMoveTheMedians() {
        val c = OnlineCalib()
        repeat(200) { c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop) }
        // 10 wide-lane frames with another VP (< 10 % of the frames)
        repeat(10) { c.observe(lanes(1200f, 400f, 1.5f), 1200f, 400f, w, h, crop) }
        assertEquals(3.5 / 1.2, c.camH!!, 5e-3)
        assertEquals(1000.0, c.cx!!, 1e-6)
        assertEquals(480.0, c.v0!!, 1e-6)
    }

    @Test
    fun framesWithoutAnEgoPairDoNotCount() {
        val c = OnlineCalib()
        repeat(300) { c.observe(listOf(lanes(1000f, 480f, 0.6f)[0]), 1000f, 480f, w, h, crop) }   // left lane only
        assertEquals(0, c.pairFrames)
        assertNull(c.camH)
    }

    @Test
    fun snapshotCarriesTheInputsThatGiveTheHeight() {
        val c = OnlineCalib()
        repeat(10) { c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop) }
        val early = c.snapshot()
        assertEquals(10, early.pairFrames)
        assertNull(early.camH); assertNull(early.widthPx)
        repeat(OnlineCalib.MIN_FRAMES) { c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop) }
        val s = c.snapshot()
        assertEquals(s.laneWidthM * (s.row!! - s.v0!!) / s.widthPx!!, s.camH!!, 1e-9)
    }

    @Test
    fun resetForgetsEverything() {
        val c = OnlineCalib()
        repeat(200) { c.observe(lanes(1000f, 480f, 0.6f), 1000f, 480f, w, h, crop) }
        assertNotNull(c.camH)
        c.reset()
        assertNull(c.camH); assertEquals(0, c.pairFrames)
    }

    @Test
    fun rowIsWhereTheTestExpectsIt() {
        // the pair is taken at row 816.9: lanes that end above it give no pair
        val short = lanes(1000f, 480f, 0.6f).map { ln -> ln.filter { it.second < 800f } }
        val c = OnlineCalib()
        repeat(200) { c.observe(short, 1000f, 480f, w, h, crop) }
        assertEquals(0, c.pairFrames)
        assertEquals(816.9, row, 1e-9)
    }

    @Test
    fun xAtInterpolatesAndRejectsOutside() {
        val ln = listOf(100f to 10f, 200f to 20f)
        assertEquals(150.0, OnlineCalib.xAt(ln, 15.0)!!, 1e-9)
        assertNull(OnlineCalib.xAt(ln, 25.0))
        assertNull(OnlineCalib.xAt(ln, 5.0))
    }

    @Test
    fun percentileMatchesNumpyLinear() {
        val s = listOf(1.0, 2.0, 3.0, 4.0, 5.0)
        assertEquals(1.4, OnlineCalib.percentile(s, 10.0), 1e-12)
        assertEquals(4.6, OnlineCalib.percentile(s, 90.0), 1e-12)
    }
}
