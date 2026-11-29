package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * amendment_7 (P1) / 7b (P1b) lane extension toward the VP. Geometry of the VN clip at 325 s (1920 x 1080, y_horizon 0.45 -> VP (960, 486)):
 * the decision lanes end at rows 667 (left) / 583 (right); an oncoming truck beyond the median has its bottom centre at (881, 588), 36.7 m.
 */
class LeadExtTest {
    private val w = 1920
    private val h = 1080
    private val left = listOf(559f to 873f, 636f to 821f, 713f to 770f, 790f to 718f, 867f to 667f)
    private val right = listOf(1369f to 873f, 1290f to 800f, 1211f to 728f, 1132f to 655f, 1054f to 583f)
    private val lane = LaneBoundary(left, right)
    private val ext = LeadExt(w / 2f, 0.45f * h)

    private fun truck(id: Int, cx: Float, bottomY: Float, range: Double) =
        Track(id, DetBox(cx - 30f, bottomY - 50f, cx + 30f, bottomY, 0.9f, 7, "truck"), 0, 3, rangeM = range)

    @Test
    fun extensionFollowsTheLineToTheVp() {
        // 867 + (960 - 867) * (667 - 588) / (667 - 486) = 907.6
        assertEquals(907.6, ext.x(left, 588f)!!.toDouble(), 0.1)
        assertEquals(LeadSelector.interpX(left, 700f)!!.toDouble(), ext.x(left, 700f)!!.toDouble(), 1e-6)   // inside the lane rows: as before
        assertNull(ext.x(left, 480f))   // above the VP row: no boundary
    }

    @Test
    fun oncomingTruckAboveTheLaneIsDroppedWithP1Only() {
        val t = truck(1, 881f, 588f, 36.7)
        assertEquals(1, LeadSelector.select(listOf(t), lane, w, h)?.id)   // vertical extension: inside
        assertNull(LeadSelector.select(listOf(t), lane, w, h, ext = ext))   // P1: outside, and outside the fallback corridor
    }

    @Test
    fun p1DoesNotApplyBeyond40m() {
        val t = truck(1, 881f, 588f, 45.0)
        assertEquals(1, LeadSelector.select(listOf(t), lane, w, h, ext = ext)?.id)
    }

    @Test
    fun egoLaneTruckBelowTheLaneTopIsKept() {
        val t = truck(2, 980f, 760f, 15.0)
        assertEquals(2, LeadSelector.select(listOf(t), lane, w, h, ext = ext)?.id)
    }

    @Test
    fun p1bLeadHoldReleasesAHeldTruckOutsideTheWidenedExtension() {
        // widened by 25 % of the lane width each side: base [819, 1107] at row 588, P1b [870, 1097]; x 881 (325 s truck) stays inside both
        val t = truck(1, 860f, 588f, 36.7)
        assertTrue(LeadHold.insideWidenedEgoLane(truck(9, 881f, 588f, 36.7), lane, ext = ext))
        assertTrue(LeadHold.insideWidenedEgoLane(t, lane))
        assertFalse(LeadHold.insideWidenedEgoLane(t, lane, ext = ext))
        val hold = LeadHold()
        hold.update(t, listOf(t), 0L, lane, ext = ext)
        assertNull(hold.update(null, listOf(t), 100_000_000L, lane, ext = ext).lead)
        val keep = LeadHold()
        keep.update(t, listOf(t), 0L, lane)
        assertEquals(1, keep.update(null, listOf(t), 100_000_000L, lane).lead?.id)
    }

    @Test
    fun p1bIgnoresShortLaneFragments() {
        val frag = listOf(1376f to 641f, 1396f to 646f)
        val full = listOf(left, frag)
        assertEquals(frag, LeadSelector.egoLaneFromUfld(full, w, h)?.right)
        assertNull(LeadSelector.egoLaneFromUfld(full, w, h, minPoints = LeadExt.P1B_MIN_LANE_POINTS))
    }
}
