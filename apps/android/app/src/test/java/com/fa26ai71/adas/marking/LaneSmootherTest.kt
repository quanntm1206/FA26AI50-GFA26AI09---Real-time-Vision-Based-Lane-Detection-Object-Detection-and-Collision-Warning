package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class LaneSmootherTest {
    private fun lane(x0: Float, vararg ys: Float) = ys.map { (x0 + (600f - it)) to it }

    @Test
    fun firstFramePassesThrough() {
        val s = LaneSmoother()
        val l = listOf(lane(100f, 600f, 590f, 580f))
        assertEquals(l, s.smooth(l))
    }

    @Test
    fun matchedLaneIsAveragedOnSharedRows() {
        val s = LaneSmoother(alpha = 0.5f, matchPx = 70f)
        s.smooth(listOf(lane(100f, 600f, 590f, 580f)))
        val out = s.smooth(listOf(lane(140f, 600f, 590f, 570f)))  // 40 px to the right, row 580 gone, row 570 new
        assertEquals(listOf(120f to 600f, 130f to 590f, 170f to 570f), out[0])
    }

    @Test
    fun farLaneIsNotMatched() {
        val s = LaneSmoother(matchPx = 70f)
        s.smooth(listOf(lane(100f, 600f, 590f)))
        val far = listOf(lane(400f, 600f, 590f))
        assertEquals(far, s.smooth(far))
    }

    @Test
    fun eachPreviousLaneMatchesOnce() {
        val s = LaneSmoother(alpha = 0.5f, matchPx = 70f)
        s.smooth(listOf(lane(100f, 600f, 590f)))
        val out = s.smooth(listOf(lane(110f, 600f, 590f), lane(120f, 600f, 590f)))
        assertEquals(105f, out[0][0].first, 1e-4f)
        assertEquals(lane(120f, 600f, 590f), out[1])
    }

    @Test
    fun resetForgetsHistoryAndMeanDxNeedsTwoRows() {
        val s = LaneSmoother()
        s.smooth(listOf(lane(100f, 600f, 590f)))
        s.reset()
        val l = listOf(lane(140f, 600f, 590f))
        assertEquals(l, s.smooth(l))
        assertNull(LaneSmoother.meanDx(lane(0f, 600f), lane(0f, 600f, 590f)))
    }
}
