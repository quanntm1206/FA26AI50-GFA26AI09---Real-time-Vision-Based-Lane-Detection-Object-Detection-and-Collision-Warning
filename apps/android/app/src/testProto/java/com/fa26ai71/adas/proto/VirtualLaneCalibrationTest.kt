package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.VirtualLaneCalibration.Failure
import com.fa26ai71.adas.proto.VirtualLaneCalibration.Step
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 6 (CAL): calibration steps on synthetic lane sequences, validation, json. */
class VirtualLaneCalibrationTest {
    private val W = 1280
    private val H = 720
    private val vx = 640f
    private val vy = 324f      // 0.45 H, inside the accepted 0.30 .. 0.60 H

    /** Lane through (vx + dx, vy) that has x = xBottom + dx at the bottom row y = H, points every 10 px from y = 710 up to y = 400. */
    private fun lane(xBottom: Float, dx: Float = 0f, px: Float = vx, py: Float = vy): List<Pair<Float, Float>> =
        generateSequence(710f) { it - 10f }.takeWhile { it >= 400f }
            .map { y -> (px + dx + (xBottom - px) * (y - py) / (H - py)) to y }.toList()

    /** Deterministic noise in -2.0 .. +2.0 px with zero mean over 11 frames. */
    private fun noise(i: Int, salt: Int): Float = (((i * 31 + salt * 17) % 11) - 5) * 0.4f

    private fun stableStraight(i: Int) = listOf(lane(480f, noise(i, 1)), lane(800f, noise(i, 2)))

    /** Feeds frames every [every] ms from [t0] until the running step ends; returns the time of the next frame. */
    private fun feed(cal: VirtualLaneCalibration, t0: Long, every: Long = 66L, make: (Int) -> List<List<Pair<Float, Float>>>): Long {
        var t = t0
        var i = 0
        while (cal.running) {
            cal.onFrame(t, make(i))
            t += every
            i++
            check(i < 10_000) { "step never ended" }
        }
        return t
    }

    private fun passStraight(cal: VirtualLaneCalibration): Long {
        cal.start()
        val t = feed(cal, 1000L) { stableStraight(it) }
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
        return t
    }

    @Test
    fun straightWithAStableVpIsAcceptedAndMovesOnToTheLeftStep() {
        val cal = VirtualLaneCalibration(W, H)
        cal.start()
        assertTrue(cal.running)
        feed(cal, 1000L) { stableStraight(it) }
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
        assertFalse(cal.running)
        assertNull(cal.failure)
        val p = cal.progress()
        assertNotNull(p.vp)
        assertEquals(vx.toDouble(), p.vp!!.x.toDouble(), 3.0)
        assertEquals(vy.toDouble(), p.vp!!.y.toDouble(), 6.0)
    }

    @Test
    fun theStraightStepRunsTenSecondsFromItsFirstFrame() {
        val cal = VirtualLaneCalibration(W, H)
        cal.start()
        var t = 5000L
        var i = 0
        while (t < 14_900L) {                   // elapsed 9.8 s at the last of these frames
            cal.onFrame(t, stableStraight(i++))
            t += 100L
        }
        assertTrue(cal.running)
        assertEquals(Step.STRAIGHT, cal.step)
        cal.onFrame(15_000L, stableStraight(i))   // elapsed exactly 10 s
        assertFalse(cal.running)
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
    }

    @Test
    fun framesBeforeStartAreIgnoredAndProgressGrowsWithTime() {
        val cal = VirtualLaneCalibration(W, H)
        val p0 = cal.onFrame(1000L, stableStraight(0))
        assertFalse(p0.running)
        assertEquals(0, p0.samples)
        cal.start()
        cal.onFrame(2000L, stableStraight(1))
        val p = cal.onFrame(7000L, stableStraight(2))
        assertEquals(0.5f, p.fraction, 1e-6f)
        assertTrue(p.running)
        assertEquals(2, p.samples)
    }

    @Test
    fun anUnstableVpIsRejected() {
        val cal = VirtualLaneCalibration(W, H)
        cal.start()
        // the VP cycles through x = 400, 640, 880 every frame: plenty of accepted VPs, median absolute deviation 240 px
        // (three positions, not two: with an odd number of frames two positions give one of them the majority and a MAD of 0)
        feed(cal, 1000L) { i ->
            val x = when (i % 3) { 0 -> 400f; 1 -> 640f; else -> 880f }
            listOf(lane(480f, px = x), lane(800f, px = x))
        }
        assertEquals(Step.STRAIGHT, cal.step)
        assertEquals(Failure.VP_UNSTABLE, cal.failure)
        assertFalse(cal.running)
        assertNull(cal.result)
        // Retry runs the step again, now on a stable sequence
        cal.retry()
        assertTrue(cal.running)
        assertNull(cal.failure)
        feed(cal, 100_000L) { stableStraight(it) }
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
    }

    @Test
    fun tooFewVpsAreRejected() {
        val cal = VirtualLaneCalibration(W, H)
        cal.start()
        // a lane pair on 20 frames only (the other frames of the 10 s see nothing)
        feed(cal, 1000L, every = 100L) { i -> if (i < 20) stableStraight(i) else emptyList() }
        assertEquals(Failure.VP_FEW, cal.failure)
        assertEquals(Step.STRAIGHT, cal.step)
    }

    @Test
    fun theLeftAndRightBottomPointsAreRecoveredWithin5Px() {
        val cal = VirtualLaneCalibration(W, H) { 1234L }
        passStraight(cal)
        cal.start()
        var t = feed(cal, 20_000L) { i -> listOf(lane(420f, noise(i, 3))) }
        assertEquals(Step.RIGHT_ON_MARKING, cal.step)
        assertNull(cal.result)
        cal.start()
        t = feed(cal, t + 1000L) { i -> listOf(lane(880f, noise(i, 4))) }
        assertTrue(t > 0)
        assertEquals(Step.DONE, cal.step)
        assertNull(cal.failure)
        val r = cal.result!!
        assertEquals(420.0, r.xLeft.toDouble(), 5.0)
        assertEquals(880.0, r.xRight.toDouble(), 5.0)
        assertEquals(vx.toDouble(), r.vpX.toDouble(), 3.0)
        assertEquals(vy.toDouble(), r.vpY.toDouble(), 6.0)
        assertEquals(W, r.imageW)
        assertEquals(H, r.imageH)
        assertEquals(1234L, r.created)
    }

    @Test
    fun aMarkingStepNeedsItsLane() {
        val cal = VirtualLaneCalibration(W, H)
        passStraight(cal)
        cal.start()
        feed(cal, 20_000L) { emptyList() }
        assertEquals(Failure.NO_LEFT_LANE, cal.failure)
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
        cal.retry()
        feed(cal, 30_000L) { listOf(lane(420f)) }
        assertEquals(Step.RIGHT_ON_MARKING, cal.step)
        cal.start()
        feed(cal, 40_000L) { listOf(lane(420f)) }       // only a left lane in the right step
        assertEquals(Failure.NO_RIGHT_LANE, cal.failure)
    }

    @Test
    fun xLeftNotLeftOfXRightIsRejected() {
        val cal = VirtualLaneCalibration(W, H)
        passStraight(cal)
        cal.start()
        // a left lane that leans the wrong way: x = 600 at y = 612 (left of the centre there) but 900 at the bottom row
        val crossing = generateSequence(710f) { it - 10f }.takeWhile { it >= 400f }.map { y -> (600f + (y - 612f) * (300f / 108f)) to y }.toList()
        val t = feed(cal, 20_000L) { listOf(crossing) }
        assertEquals(Step.RIGHT_ON_MARKING, cal.step)
        cal.start()
        feed(cal, t + 1000L) { listOf(lane(800f)) }
        assertEquals(Failure.ORDER, cal.failure)
        assertNull(cal.result)
        assertEquals(Step.RIGHT_ON_MARKING, cal.step)
        cal.retry()                                     // both marking steps again, the VP is kept
        assertEquals(Step.LEFT_ON_MARKING, cal.step)
        assertTrue(cal.running)
        assertNull(cal.failure)
    }

    @Test
    fun aWidthOutsideQuarterAndNinetyPercentOfTheImageIsRejected() {
        for ((xl, xr) in listOf(600f to 700f, 50f to 1250f)) {
            val cal = VirtualLaneCalibration(W, H)
            passStraight(cal)
            cal.start()
            val t = feed(cal, 20_000L) { listOf(lane(xl)) }
            cal.start()
            feed(cal, t + 1000L) { listOf(lane(xr)) }
            assertEquals("$xl..$xr", Failure.WIDTH, cal.failure)
            assertNull(cal.result)
        }
    }

    @Test
    fun validateBoundaries() {
        assertNull(VirtualLaneCalibration.validate(0.0, 320.0, 1280))             // 0.25 W is allowed
        assertEquals(Failure.WIDTH, VirtualLaneCalibration.validate(0.0, 319.9, 1280))
        assertNull(VirtualLaneCalibration.validate(100.0, 1252.0, 1280))          // 0.9 W = 1152 is allowed
        assertEquals(Failure.WIDTH, VirtualLaneCalibration.validate(100.0, 1252.1, 1280))
        assertEquals(Failure.ORDER, VirtualLaneCalibration.validate(500.0, 500.0, 1280))
        assertEquals(Failure.ORDER, VirtualLaneCalibration.validate(700.0, 500.0, 1280))
        assertEquals(Failure.ORDER, VirtualLaneCalibration.validate(Double.NaN, 500.0, 1280))
    }

    @Test
    fun restartForgetsEverything() {
        val cal = VirtualLaneCalibration(W, H)
        passStraight(cal)
        cal.restart()
        assertEquals(Step.STRAIGHT, cal.step)
        assertFalse(cal.running)
        assertNull(cal.failure)
        assertNull(cal.result)
        assertEquals(0, cal.progress().samples)
    }

    @Test
    fun resultJsonRoundTripAndValidation() {
        val r = VirtualLaneCalibration.Result(640f, 324f, 420f, 880f, 1280, 720, 99L)
        val j = r.toJson()
        for (k in listOf("vp_x", "vp_y", "x_left", "x_right", "image_w", "image_h", "created")) assertTrue(k, j.has(k))
        assertEquals(r, VirtualLaneCalibration.Result.fromJson(j.toString()))
        assertEquals(0L, VirtualLaneCalibration.Result.fromJson("""{"vp_x":640,"vp_y":324,"x_left":420,"x_right":880,"image_w":1280,"image_h":720}""").created)
        for (bad in listOf(
            "not json",
            """{"vp_x":640,"vp_y":324,"x_left":420,"x_right":880,"image_w":1280}""",
            """{"vp_x":640,"vp_y":324,"x_left":880,"x_right":420,"image_w":1280,"image_h":720}""",
            """{"vp_x":640,"vp_y":800,"x_left":420,"x_right":880,"image_w":1280,"image_h":720}""",
            """{"vp_x":640,"vp_y":324,"x_left":420,"x_right":880,"image_w":0,"image_h":720}""",
            """{"vp_x":"a","vp_y":324,"x_left":420,"x_right":880,"image_w":1280,"image_h":720}""",
        )) {
            try {
                VirtualLaneCalibration.Result.fromJson(bad)
                throw AssertionError("accepted: $bad")
            } catch (_: IllegalArgumentException) {
            }
        }
    }

    @Test
    fun resultScalesToAnotherFrameSizeAndBuildsTheVirtualLane() {
        val r = VirtualLaneCalibration.Result(640f, 324f, 420f, 880f, 1280, 720, 0L)
        assertTrue(r === r.scaledTo(1280, 720))
        val s = r.scaledTo(640, 360)
        assertEquals(VirtualLaneCalibration.Result(320f, 162f, 210f, 440f, 640, 360, 0L), s)
        val vl = r.virtualLane(640, 360)
        assertEquals(320f, vl.x0, 1e-4f)
        assertEquals(162f, vl.y0, 1e-4f)
        assertEquals(210f, vl.xL, 1e-4f)
        assertEquals(440f, vl.xR, 1e-4f)
        assertEquals(640, vl.imageW)
    }
}
