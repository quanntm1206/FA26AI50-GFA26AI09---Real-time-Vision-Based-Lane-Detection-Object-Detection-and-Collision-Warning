package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** LanePlausibility (amendment 6, VP): one test per rule on hand-made lanes; the shared fixtures are in LaneMirrorFixtureTest. */
class LanePlausibilityTest {
    private val rows = listOf(570, 540, 510, 480, 450, 420, 390, 360)
    private val vp = VpPoint(500f, 300f)

    /** 1000 x 600; boundary x 350 / 650 at the bottom row, so the virtual width is y - 300 (210 at y_ref = 510) */
    private val virtual = VirtualLane.fromCalibration(vp, 350f, 650f, 1000, 600)

    /** x = 500 + s * (y - 300): a straight lane through the vanishing point */
    private fun through(s: Float, offsetX: Float = 0f): List<Pair<Float, Float>> =
        rows.map { (500f + offsetX + s * (it - 300f)) to it.toFloat() }

    private val egoL = through(-0.75f)      // x at 510: 342.5
    private val egoR = through(0.75f)       // 657.5, width 315 = 1.5 x 210

    private fun box(x1: Float, y1: Float, x2: Float, y2: Float) = OcclusionBox(x1, y1, x2, y2, 0.9f, "car")

    private fun reasons(vararg kv: Pair<String, Int>): Map<String, Int> =
        LanePlausibility.REASONS.associateWith { 0 } + kv.toMap()

    @Test
    fun constantsAreTheInitialValuesOfTheProtocol() {
        assertEquals(60f, LanePlausibility.TOL_VP_PX, 0f)
        assertEquals(0.9f, LanePlausibility.MIN_WIDTH_RATIO, 0f)
        assertEquals(2.6f, LanePlausibility.MAX_WIDTH_RATIO, 0f)
        assertEquals(6f, LanePlausibility.TOL_J_PX, 0f)
        assertEquals(0.85, LanePlausibility.Y_REF_FRAC, 0.0)
        val d = LanePlausibility()
        assertEquals(60f, d.tolVpPx, 0f)
        assertEquals(0.9f, d.minWidthRatio, 0f)
        assertEquals(2.6f, d.maxWidthRatio, 0f)
        assertEquals(6f, d.tolJPx, 0f)
    }

    @Test
    fun aCleanEgoPairPassesUnchangedWithAllReasonKeysAtZero() {
        val out = LanePlausibility().apply(listOf(egoL, egoR), vp, virtual, null)
        assertEquals(listOf(egoL, egoR), out.lanes)
        assertEquals(reasons(), out.reasons)
        assertEquals(5, out.reasons.size)
    }

    @Test
    fun noLanesGiveNoLanes() {
        val out = LanePlausibility().apply(emptyList(), vp, virtual, box(0f, 0f, 1000f, 600f))
        assertTrue(out.lanes.isEmpty())
        assertEquals(reasons(), out.reasons)
    }

    @Test
    fun aLaneWhoseLineMissesTheVanishingPointByMoreThanTheToleranceIsDropped() {
        val vertical = rows.map { 100f to it.toFloat() }                      // 400 px from vp.x at y = 300
        val farAdjacent = through(1.5f, offsetX = 80f)                        // 80 px
        val nearAdjacent = through(1.5f, offsetX = 40f)                       // 40 px: stays
        val out = LanePlausibility().apply(listOf(vertical, egoL, egoR, farAdjacent, nearAdjacent), vp, virtual, null)
        assertEquals(listOf(egoL, egoR, nearAdjacent), out.lanes)
        assertEquals(reasons("vp" to 2), out.reasons)
    }

    @Test
    fun theVpToleranceIsAConstructorParameter() {
        val nearAdjacent = through(1.5f, offsetX = 40f)
        assertEquals(listOf(egoL, egoR), LanePlausibility(tolVpPx = 30f).apply(listOf(egoL, egoR, nearAdjacent), vp, virtual, null).lanes)
        assertEquals(listOf(egoL, egoR, nearAdjacent), LanePlausibility(tolVpPx = 50f).apply(listOf(egoL, egoR, nearAdjacent), vp, virtual, null).lanes)
    }

    @Test
    fun theVpDistanceUsesTheVanishingPointItIsGiven() {
        val shifted = VpPoint(555f, 300f)       // egoL / egoR now miss it by 55 px
        val out = LanePlausibility(tolVpPx = 50f).apply(listOf(egoL, egoR), shifted, virtual, null)
        assertTrue(out.lanes.isEmpty())
        assertEquals(reasons("vp" to 2), out.reasons)
        assertEquals(2, LanePlausibility().apply(listOf(egoL, egoR), shifted, virtual, null).lanes.size)
    }

    @Test
    fun aLaneWithoutALowerLineIsNotJudgedByTheVpRule() {
        val short = listOf(100f to 340f, 100f to 320f, 100f to 300f)           // one point in its lower 40 %: no line
        val out = LanePlausibility().apply(listOf(short), vp, virtual, null)
        assertEquals(listOf(short), out.lanes)
        assertEquals(reasons(), out.reasons)
    }

    /** a lane 1.5 x 270 px left of the VP line, +-12 px zig-zag on every other row: RMS about 11.7 px, lower line within 4 px of the VP */
    private val zigzag = through(-1.5f).mapIndexed { i, p -> (p.first + if (i % 2 == 0) 12f else -12f) to p.second }

    @Test
    fun aLaneWithAQuadraticRmsResidualAboveTheToleranceIsDropped() {
        val out = LanePlausibility().apply(listOf(zigzag, egoL, egoR), vp, virtual, null)
        assertEquals(listOf(egoL, egoR), out.lanes)
        assertEquals(reasons("jitter" to 1), out.reasons)
        val rms = LanePlausibility.quadraticRms(zigzag)!!
        assertTrue("rms $rms", rms > 11f && rms < 12f)
    }

    @Test
    fun theJitterToleranceIsAConstructorParameter() {
        val out = LanePlausibility(tolJPx = 20f).apply(listOf(zigzag, egoL, egoR), vp, virtual, null)
        assertEquals(listOf(zigzag, egoL, egoR), out.lanes)
        assertEquals(reasons(), out.reasons)
    }

    @Test
    fun quadraticRmsIsZeroOnACurveAndNullForTooFewPoints() {
        val curve = rows.map { y -> (300f + 0.001f * (y - 450f) * (y - 450f)) to y.toFloat() }
        assertEquals(0.0, LanePlausibility.quadraticRms(curve)!!, 1e-2)
        assertNull(LanePlausibility.quadraticRms(curve.take(3)))
        assertNull(LanePlausibility.quadraticRms(List(5) { 100f to 400f }))        // all on one row: singular
    }

    @Test
    fun anEgoPairThatIsTooNarrowForTheVirtualLaneIsDroppedAsAPair() {
        val nl = through(-0.25f)
        val nr = through(0.25f)                                                 // width 105 at 510 = 0.5 x 210
        val adj = through(1.5f, offsetX = 40f)
        val out = LanePlausibility().apply(listOf(nl, nr, adj), vp, virtual, null)
        assertEquals(listOf(adj), out.lanes)
        assertEquals(reasons("width" to 2), out.reasons)
    }

    @Test
    fun anEgoPairThatIsTooWideIsDroppedAndTheRatiosAreParameters() {
        val wl = through(-1.75f)
        val wr = through(1.75f)                                                 // width 735 = 3.5 x 210
        val out = LanePlausibility().apply(listOf(wl, wr), vp, virtual, null)
        assertTrue(out.lanes.isEmpty())
        assertEquals(reasons("width" to 2), out.reasons)
        assertEquals(listOf(wl, wr), LanePlausibility(maxWidthRatio = 3.6f).apply(listOf(wl, wr), vp, virtual, null).lanes)
        val nl = through(-0.25f)
        val nr = through(0.25f)
        assertEquals(listOf(nl, nr), LanePlausibility(minWidthRatio = 0.4f).apply(listOf(nl, nr), vp, virtual, null).lanes)
    }

    @Test
    fun theEgoPairIsTheNearestLanePerSideAtYRefAndOneSideIsNotJudged() {
        // the lone left lane has no right partner: not judged, even though its width would be nonsense
        assertEquals(listOf(through(-0.25f)), LanePlausibility().apply(listOf(through(-0.25f)), vp, virtual, null).lanes)
        // adjacent lanes further out are no ego candidates: the pair stays egoL / egoR (ratio 1.5)
        val far = through(-1.5f, offsetX = -40f)
        val out = LanePlausibility().apply(listOf(far, egoL, egoR, through(1.5f, offsetX = 40f)), vp, virtual, null)
        assertEquals(4, out.lanes.size)
        assertEquals(reasons(), out.reasons)
    }

    @Test
    fun egoPairExtrapolatesTheLowerLineToYRefAndSplitsAtTheImageCentre() {
        val (l, r) = LanePlausibility.egoPair(listOf(through(1.5f, offsetX = 40f), egoR, egoL, through(-1.5f, offsetX = -40f)), 1000f, 510.0)
        assertEquals(egoL, l)
        assertEquals(egoR, r)
        val (l2, r2) = LanePlausibility.egoPair(listOf(egoL), 1000f, 510.0)
        assertEquals(egoL, l2)
        assertNull(r2)
        assertEquals(-1 to -1, LanePlausibility.egoIndices(emptyList(), 1000f, 510.0))
        assertEquals(2 to 0, LanePlausibility.egoIndices(listOf(egoR, egoL.take(2), egoL), 1000f, 510.0))
    }

    @Test
    fun theLeadBoxCutsEveryLaneAtItsBottomEdgeAndKeepsTheNearPart() {
        // lead box over the ego column: points with y < 470 and x in [420, 580] go, with everything above the lowest of them
        val adj = through(1.5f, offsetX = 40f)                                  // x >= 630: beside the box
        val out = LanePlausibility().apply(listOf(egoL, egoR, adj), vp, virtual, box(420f, 380f, 580f, 470f))
        assertEquals(listOf(egoL.take(6), egoR.take(6), adj), out.lanes)
        assertEquals(reasons("lead_truncated" to 2), out.reasons)
    }

    @Test
    fun aLaneThatPassesUnderTheBoxKeepsThePartBelowIt() {
        // box right of the ego column; of the right lane only (612.5, 450) is inside [600, 700] x (y < 470): cut at 450, rows below stay
        val out = LanePlausibility().apply(listOf(egoL, egoR), vp, virtual, box(600f, 400f, 700f, 470f))
        assertEquals(listOf(egoL, egoR.take(4)), out.lanes)
        assertEquals(reasons("lead_truncated" to 1), out.reasons)
    }

    @Test
    fun aLaneEntirelyBehindTheBoxIsDropped() {
        val far = listOf(500f to 340f, 500f to 320f, 500f to 300f)
        val out = LanePlausibility().apply(listOf(far, egoL, egoR), vp, virtual, box(420f, 250f, 580f, 470f))
        assertEquals(listOf(egoL.take(6), egoR.take(6)), out.lanes)
        assertEquals(reasons("lead_truncated" to 3, "lead_empty" to 1), out.reasons)
    }

    @Test
    fun aBoxBesideTheLanesAndNoBoxChangeNothing() {
        val lanes = listOf(egoL, egoR)
        assertEquals(lanes, LanePlausibility().apply(lanes, vp, virtual, box(0f, 380f, 100f, 470f)).lanes)
        assertEquals(reasons(), LanePlausibility().apply(lanes, vp, virtual, box(0f, 380f, 100f, 470f)).reasons)
        assertEquals(lanes, LanePlausibility().apply(lanes, vp, virtual, null).lanes)
    }

    @Test
    fun theBoxEdgesAreInsideAndAPointOnTheBottomEdgeStays() {
        // x range [410, 410] holds the egoL point (410, 420); y < 420 is false for it (y2 = 420): untouched
        val lanes = listOf(egoL)
        assertEquals(lanes, LanePlausibility().apply(lanes, vp, virtual, box(410f, 380f, 410f, 420f)).lanes)
        // y2 = 421: the point is above the bottom edge and on the left / right edge of the range: cut there, y 420 and above go
        assertEquals(listOf(egoL.take(5)), LanePlausibility().apply(lanes, vp, virtual, box(410f, 380f, 410f, 421f)).lanes)
    }

    @Test
    fun rulesRunInOrderSoADroppedLaneNeverCountsForTheEgoPair() {
        // the jittery lane is the nearest left lane at y_ref and would make a too narrow pair (174.5 = 0.83 x 210) with egoR, but it is gone
        // before the ego pair is chosen: egoL / egoR pair up normally
        val nearZig = through(-0.1f).mapIndexed { i, p -> (p.first + if (i % 2 == 0) 12f else -12f) to p.second }
        val out = LanePlausibility().apply(listOf(nearZig, egoL, egoR), vp, virtual, null)
        assertEquals(listOf(egoL, egoR), out.lanes)
        assertEquals(reasons("jitter" to 1), out.reasons)
    }

    @Test
    fun geometryVirtualLaneIsUsedLikeACalibratedOne() {
        // 630 px ego width at y_ref = 510: 3.0 x the calibrated virtual width (210), 2.5 x the car-width corridor (252)
        val sl = through(-1.5f)
        val sr = through(1.5f)
        val geo = VirtualLane.fromGeometry(vp, 1000, 600, 1.8f, 1.5f, 800f)
        assertEquals(listOf(sl, sr), LanePlausibility().apply(listOf(sl, sr), vp, geo, null).lanes)
        assertTrue(LanePlausibility().apply(listOf(sl, sr), vp, virtual, null).lanes.isEmpty())
    }

    // K33: LanePlausibility runs on the lanes LaneCleaner.cleanImage returns (image pixels). 1000 x 600 image, lane crop top 150, crop 1000 x 450.
    private val cleanSx = 1000.0 / 1640.0
    private val cleanSy = 450.0 / 590.0

    private fun cleaned(lanes: List<List<Pair<Float, Float>>>) = LaneCleaner.cleanImage(lanes, cleanSx, cleanSy, 0.0, 150.0)

    private fun assertLanesNear(expected: List<List<Pair<Float, Float>>>, actual: List<List<Pair<Float, Float>>>, delta: Double = 0.05) {
        assertEquals(expected.size, actual.size)
        for ((e, a) in expected.zip(actual)) {
            assertEquals(e.size, a.size)
            for ((pe, pa) in e.zip(a)) {
                assertEquals(pe.first.toDouble(), pa.first.toDouble(), delta)
                assertEquals(pe.second.toDouble(), pa.second.toDouble(), delta)
            }
        }
    }

    @Test
    fun cleanedLanesInImageCoordinatesKeepTheEgoPairAndStillLoseTheLaneOffTheVp() {
        val vertical = rows.map { 100f to it.toFloat() }
        val adj = through(1.5f, offsetX = 40f)
        val out = LanePlausibility().apply(cleaned(listOf(egoL, egoR, vertical, adj)), vp, virtual, null)
        assertLanesNear(listOf(egoL, egoR, adj), out.lanes)
        assertEquals(reasons("vp" to 1), out.reasons)
    }

    @Test
    fun theVpOfTheCleanedEgoPairIsInsideTheHorizonBandOfTheImage() {
        val (l, r) = LanePlausibility.egoPair(cleaned(listOf(egoL, egoR)), 1000f, LanePlausibility.Y_REF_FRAC * 600)
        val est = VanishingPoint(1000, 600)
        repeat(VanishingPoint.MIN_ACCEPTED) { assertTrue(est.update(l, r)) }
        assertTrue(est.isEstablished())
        assertEquals(500.0, est.vp().x.toDouble(), 0.5)
        assertEquals(300.0, est.vp().y.toDouble(), 0.5)
        assertTrue(est.vp().y >= 0.3f * 600 && est.vp().y <= 0.6f * 600)
    }

    @Test
    fun aBarOnTheFarRowsDropsTheRawLaneByJitterButNotTheCleanedOne() {
        val adj = through(1.5f, offsetX = 40f)
        val barred = adj.mapIndexed { i, (x, y) -> if (i >= 6) (x + 100f) to y else x to y }
        assertEquals(reasons("jitter" to 1), LanePlausibility().apply(listOf(egoL, egoR, barred), vp, virtual, null).reasons)
        val out = LanePlausibility().apply(cleaned(listOf(egoL, egoR, barred)), vp, virtual, null)
        assertEquals(reasons(), out.reasons)
        assertEquals(3, out.lanes.size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsAnEmptyWidthBand() { LanePlausibility(minWidthRatio = 2f, maxWidthRatio = 1f) }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsANonPositiveTolerance() { LanePlausibility(tolVpPx = 0f) }
}
