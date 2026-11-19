package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.LanePlausibility
import com.fa26ai71.adas.marking.LaneCleaner
import com.fa26ai71.adas.marking.VanishingPoint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets
import kotlin.math.abs

/**
 * K33 (amendment 6): the VP estimator and the lane_vp filter run on the CLEANED lanes (cleaner -> vpStage -> smoother), in image
 * coordinates. Synthetic 1000 x 720 frame, lane crop top 122 (0.17 H), CULane-aspect crop 1000 x 360: lanes through the vanishing point
 * (500, 240), 0.33 H, inside the 0.30 .. 0.60 H band of the estimator.
 */
class VpStageOrderTest {
    private val w = 1000
    private val h = 720
    private val top = 122.0
    private val sx = w / 1640.0
    private val sy = 360.0 / 590.0
    private val vpX = 500f
    private val vpY = 240f

    private fun pipe(): AdasPipeline = AdasPipeline(
        yolo = null,
        ufldRuntime = null,
        clrnetRuntime = null,
        sizePrior = RangeSizePrior.fromJson(load("size_prior_v1.json")),
        safeGap = SafeGapRule.fromJson(load("safe_gap_rule_v2.json")),
        bumperOffsetM = 1.6,
        fyOverride = null,
        yHorizonFrac = 0.45f,
        adverse = false,
    )

    /** x = 500 + s * (y - 240): a straight lane through the vanishing point, image pixels, rows 480 .. 300 every 10 px (near -> far). */
    private fun lane(s: Float): List<Pair<Float, Float>> = (480 downTo 300 step 10).map { y -> (vpX + s * (y - vpY)) to y.toFloat() }

    private val egoL = lane(-0.8f)
    private val egoR = lane(0.8f)

    /** a vertical lane at x = 100: 400 px from the VP column, no ego candidate (left of the ego pair) */
    private val vertical = (480 downTo 300 step 10).map { y -> 100f to y.toFloat() }

    private fun clean(lanes: List<List<Pair<Float, Float>>>) = LaneCleaner.cleanImage(lanes, sx, sy, 0.0, top)

    @Test
    fun lanesInImageCoordinatesConvergeToAVpInsideTheHorizonBand() {
        val p = pipe()
        assertTrue(p.vpEstimate() == null)
        for (k in 0 until 6) p.cleanVpStage(listOf(egoL, egoR), w, h, sx, sy, 0.0, top)
        assertTrue(p.vpEstablished())
        val vp = p.vpEstimate()!!
        assertEquals(vpX.toDouble(), vp.x.toDouble(), 1.0)
        assertEquals(vpY.toDouble(), vp.y.toDouble(), 1.0)
        assertTrue("vp.y ${vp.y}", vp.y >= 0.30f * h && vp.y <= 0.60f * h)
    }

    @Test
    fun withLaneVpOnTheEgoPairSurvivesAndTheLaneOffTheVpIsDroppedOnceEstablished() {
        val p = pipe()
        p.setLaneVp(true)
        val ego = listOf(egoL, egoR)
        val all = listOf(egoL, egoR, vertical)
        for (k in 0 until 8) {
            val out = p.cleanVpStage(all, w, h, sx, sy, 0.0, top)
            if (k < VanishingPoint.MIN_ACCEPTED - 1) {
                // fallback VP only: the filter is not active yet, the cleaned lanes pass
                assertEquals("result $k", clean(all), out)
            } else {
                assertEquals("result $k", 2, out.size)
                assertEquals(clean(ego), out)
            }
        }
        assertTrue(p.vpEstablished())
    }

    @Test
    fun withLaneVpOffTheLanesAreTheCleanersOutputAndTheEstimatorOnlyLogs() {
        val p = pipe()
        val all = listOf(egoL, egoR, vertical)
        for (k in 0 until 8) assertEquals(clean(all), p.cleanVpStage(all, w, h, sx, sy, 0.0, top))
        assertEquals(vpY.toDouble(), p.vpEstimate()!!.y.toDouble(), 1.0)
    }

    @Test
    fun theEstimatorSeesTheCleanedLaneNotTheRawOne() {
        // two outliers 120 px to the right of the left lane at its two nearest rows: they tilt the line of its lower 40 % (the raw pair
        // never intersects inside the band), the cleaner removes them before the estimator and the filter
        val bad = egoL.mapIndexed { i, (x, y) -> if (i < 2) (x + 120f) to y else x to y }
        val raw = VanishingPoint(w, h)
        repeat(6) { raw.update(LanePlausibility.egoPair(listOf(bad, egoR), w.toFloat(), 0.85 * h).first, egoR) }
        assertFalse("raw VP ${raw.vp()} established ${raw.isEstablished()}", raw.isEstablished() && abs(raw.vp().y - vpY) < 5f)

        val p = pipe()
        p.setLaneVp(true)
        var out: List<List<Pair<Float, Float>>> = emptyList()
        repeat(7) { out = p.cleanVpStage(listOf(bad, egoR), w, h, sx, sy, 0.0, top) }
        assertTrue(p.vpEstablished())
        val vp = p.vpEstimate()!!
        assertEquals(vpX.toDouble(), vp.x.toDouble(), 1.0)
        assertEquals(vpY.toDouble(), vp.y.toDouble(), 1.0)
        assertEquals(2, out.size)         // the cleaned left lane is straight again: neither the vp nor the jitter rule drops it
        assertEquals(clean(listOf(bad, egoR)), out)
    }

    @Test
    fun theCurvePathsGetTheSameStage() {
        val all = listOf(egoL, egoR, vertical)
        val off = pipe()
        var curvesOff = emptyList<com.fa26ai71.adas.marking.LaneCurve>()
        repeat(8) { curvesOff = off.cleanCurvesVpStage(all, w, h, sx, sy, 0.0, top) }
        assertEquals(LaneCleaner.cleanImageCurves(all, sx, sy, 0.0, top), curvesOff)      // lane_vp=off: the cleaner's curves untouched
        val on = pipe()
        on.setLaneVp(true)
        var curvesOn = emptyList<com.fa26ai71.adas.marking.LaneCurve>()
        repeat(8) { curvesOn = on.cleanCurvesVpStage(all, w, h, sx, sy, 0.0, top) }
        assertEquals(2, curvesOn.size)
        assertEquals(LaneCleaner.cleanImageCurves(listOf(egoL, egoR), sx, sy, 0.0, top), curvesOn)
        assertNotNull(on.vpEstimate())
    }

    private fun load(path: String): String {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing classpath resource $path")
        return stream.bufferedReader(StandardCharsets.UTF_8).readText()
    }
}
