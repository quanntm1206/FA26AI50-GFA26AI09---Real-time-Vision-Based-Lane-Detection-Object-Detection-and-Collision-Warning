package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** LaneOcclusion (amendment 4b, O1): hand-made lanes and boxes; the shared fixtures are in LaneMirrorFixtureTest. */
class LaneOcclusionTest {
    private fun lane(vararg p: Pair<Int, Int>): List<Pair<Float, Float>> = p.map { it.first.toFloat() to it.second.toFloat() }

    private fun box(x1: Int, y1: Int, x2: Int, y2: Int, cls: String = "car", conf: Float = 0.9f) =
        OcclusionBox(x1.toFloat(), y1.toFloat(), x2.toFloat(), y2.toFloat(), conf, cls)

    /** x = 100 lane from y 500 up to y 300, every 20 px: 11 points */
    private val vertical = lane(100 to 500, 100 to 480, 100 to 460, 100 to 440, 100 to 420, 100 to 400, 100 to 380, 100 to 360, 100 to 340, 100 to 320, 100 to 300)

    @Test
    fun constantsAreTheRegisteredOnes() {
        assertEquals(setOf("car", "truck", "bus", "motorcycle"), LaneOcclusion.VEHICLE_CLASSES)
        assertEquals(0.3f, LaneOcclusion.MIN_CONF, 0f)
        assertEquals(0.5, LaneOcclusion.DROP_SHARE, 0.0)
    }

    @Test
    fun noVehicleBoxesReturnsTheInputUnchanged() {
        val lanes = listOf(vertical)
        assertSame(lanes, LaneOcclusion.apply(lanes, emptyList()))
        assertSame(lanes, LaneOcclusion.apply(lanes, listOf(box(90, 300, 110, 500, cls = "person"))))
    }

    @Test
    fun laneIsTruncatedAtTheBottomEdgeOfTheFirstBoxItEnters() {
        // box y 400..420 (bottom edge 420): points at 420 and 400 are inside (2 of 11); the lane keeps y > 420 only, nothing above the box
        val out = LaneOcclusion.apply(listOf(vertical), listOf(box(90, 400, 110, 420)))
        assertEquals(listOf(lane(100 to 500, 100 to 480, 100 to 460, 100 to 440)), out)
    }

    @Test
    fun laneWithHalfOfItsPointsInsideIsDropped() {
        val four = lane(100 to 500, 100 to 480, 100 to 460, 100 to 440)
        val other = lane(500 to 500, 500 to 480)
        assertEquals(listOf(other), LaneOcclusion.apply(listOf(four, other), listOf(box(90, 430, 110, 470))))   // 460, 440 inside = 2 / 4
        val five = lane(100 to 500, 100 to 480, 100 to 460, 100 to 440, 100 to 420)
        assertEquals(listOf(lane(100 to 500, 100 to 480, 100 to 460)), LaneOcclusion.apply(listOf(five), listOf(box(90, 410, 110, 445))))   // 2 / 5 = 40 %: kept, truncated
    }

    @Test
    fun laneEnteringFromTheSideIsCutAtTheBottomEdge() {
        val slanted = lane(100 to 500, 120 to 480, 140 to 460, 160 to 440, 180 to 420, 200 to 400)
        // only the last point is inside; the lane ran beside the box from y 470 up, so everything at or above the bottom edge 470 goes
        assertEquals(listOf(lane(100 to 500, 120 to 480)), LaneOcclusion.apply(listOf(slanted), listOf(box(190, 380, 300, 470))))
    }

    @Test
    fun overlappingBoxesUseTheLowestBottomEdge() {
        val ln = lane(60 to 520, 70 to 505, 80 to 495, 90 to 480, 100 to 460, 110 to 440, 120 to 420, 130 to 400, 140 to 380)
        // (90, 480) is the first point inside, in both boxes (bottom edges 490 and 500): cut at 500, so (80, 495), beside the boxes
        // but above that edge, goes too (the smaller edge 490 would keep it)
        val boxes = listOf(box(90, 440, 110, 490), box(90, 430, 110, 500))
        assertEquals(listOf(lane(60 to 520, 70 to 505)), LaneOcclusion.apply(listOf(ln), boxes))
    }

    @Test
    fun onlyVehicleClassesWithEnoughConfidenceCount() {
        val over = listOf(vertical)
        assertSame(over, LaneOcclusion.apply(over, listOf(box(90, 300, 110, 500, cls = "person"), box(90, 300, 110, 500, cls = "bicycle"))))
        assertSame(over, LaneOcclusion.apply(over, listOf(box(90, 300, 110, 500, conf = 0.29f))))
        for (cls in listOf("car", "truck", "bus", "motorcycle")) {
            assertTrue(cls, LaneOcclusion.apply(over, listOf(box(90, 300, 110, 500, cls = cls, conf = 0.3f))).isEmpty())   // all points inside
        }
    }

    @Test
    fun boxEdgesAreInside() {
        val ln = lane(100 to 500, 100 to 480, 100 to 460, 100 to 440, 100 to 420, 100 to 400)
        // the point at y 420 sits exactly on the top edge: inside, so it is the first inside point and the cut is the bottom edge 430
        assertEquals(listOf(lane(100 to 500, 100 to 480, 100 to 460, 100 to 440)), LaneOcclusion.apply(listOf(ln), listOf(box(100, 420, 110, 430))))
    }

    @Test
    fun laneBesideABoxIsUntouched() {
        val lanes = listOf(vertical)
        assertEquals(lanes, LaneOcclusion.apply(lanes, listOf(box(200, 300, 300, 500))))
    }
}
