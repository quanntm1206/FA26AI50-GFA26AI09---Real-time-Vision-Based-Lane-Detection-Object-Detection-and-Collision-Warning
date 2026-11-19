package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** LaneRowFilter (amendment 4b, C1): hand-made lanes; the shared fixtures are in LaneMirrorFixtureTest. */
class LaneRowFilterTest {
    private fun lane(vararg p: Pair<Int, Int>): List<Pair<Float, Float>> = p.map { it.first.toFloat() to it.second.toFloat() }

    @Test
    fun constantsAreTheRegisteredOnes() {
        assertEquals(2.0, LaneRowFilter.MIN_CELLS, 0.0)
        assertEquals(0.15, LaneRowFilter.SLOPE, 0.0)
        assertEquals(3, LaneRowFilter.MAX_DROPS)
        assertEquals(100, LaneRowFilter.DEFAULT_GRID)
    }

    @Test
    fun straightLaneIsUnchanged() {
        val ln = lane(100 to 500, 102 to 490, 104 to 480, 106 to 470)
        assertEquals(listOf(ln), LaneRowFilter.filter(listOf(ln), 10f))
    }

    @Test
    fun emptyInputGivesEmptyOutput() {
        assertTrue(LaneRowFilter.filter(emptyList(), 10f).isEmpty())
        assertTrue(LaneRowFilter.filter(listOf(emptyList()), 10f).isEmpty())
    }

    @Test
    fun aSingleBarRowIsRemoved() {
        val out = LaneRowFilter.filter(listOf(lane(100 to 500, 102 to 490, 150 to 480, 104 to 470, 106 to 460)), 10f)
        assertEquals(listOf(lane(100 to 500, 102 to 490, 104 to 470, 106 to 460)), out)
    }

    @Test
    fun laneStopsAfterThreeConsecutiveDrops() {
        val out = LaneRowFilter.filter(
            listOf(lane(100 to 500, 101 to 490, 200 to 480, 210 to 470, 220 to 460, 103 to 450, 104 to 440)), 10f,
        )
        assertEquals(listOf(lane(100 to 500, 101 to 490)), out)
    }

    @Test
    fun twoDropsThenARecoveryKeepTheLane() {
        val out = LaneRowFilter.filter(listOf(lane(100 to 500, 200 to 490, 210 to 480, 102 to 470, 103 to 460)), 10f)
        assertEquals(listOf(lane(100 to 500, 102 to 470, 103 to 460)), out)
    }

    @Test
    fun dropCountResetsAfterAKeptPoint() {
        val out = LaneRowFilter.filter(
            listOf(lane(100 to 500, 200 to 490, 210 to 480, 101 to 470, 220 to 460, 230 to 450, 102 to 440, 103 to 430)), 10f,
        )
        assertEquals(listOf(lane(100 to 500, 101 to 470, 102 to 440, 103 to 430)), out)
    }

    @Test
    fun limitIsInclusiveAndGrowsWithDy() {
        // cell 10: two cells = 20 px. dx 20 at dy 10 is kept, dx 21 dropped.
        assertEquals(listOf(lane(100 to 500, 120 to 490)), LaneRowFilter.filter(listOf(lane(100 to 500, 120 to 490, 141 to 480)), 10f))
        // dy 300: 0.15 * 300 = 45 > 20, so dx 35 is kept; at dy 100 the limit is 20 and dx 35 is dropped
        assertEquals(listOf(lane(100 to 600, 135 to 300)), LaneRowFilter.filter(listOf(lane(100 to 600, 135 to 300)), 10f))
        assertEquals(listOf(lane(100 to 600, 101 to 490)), LaneRowFilter.filter(listOf(lane(100 to 600, 135 to 500, 101 to 490)), 10f))
    }

    @Test
    fun comparesWithThePreviousKeptPointAndSmallCellsTightenTheLimit() {
        // cell 1: limit max(2, 0.15 dy) = 2 at dy 10: dx 5 is a drop, with cell 10 (limit 20) it is kept
        val ln = lane(100 to 500, 105 to 490)
        assertEquals(listOf(lane(100 to 500)), LaneRowFilter.filter(listOf(ln), 1f))
        assertEquals(listOf(ln), LaneRowFilter.filter(listOf(ln), 10f))
    }

    @Test
    fun lanesAreFilteredIndependentlyAndKeepTheirOrder() {
        val a = lane(100 to 500, 300 to 490, 101 to 480)
        val b = lane(700 to 500, 701 to 490)
        assertEquals(listOf(lane(100 to 500, 101 to 480), b), LaneRowFilter.filter(listOf(a, b), 10f))
    }

    @Test(expected = IllegalArgumentException::class)
    fun zeroCellIsRejected() { LaneRowFilter.filter(emptyList(), 0f) }
}
