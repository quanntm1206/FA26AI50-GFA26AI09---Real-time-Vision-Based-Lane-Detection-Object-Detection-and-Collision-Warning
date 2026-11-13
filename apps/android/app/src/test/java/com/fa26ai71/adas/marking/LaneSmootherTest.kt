package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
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

    @Test
    fun holdKeepsLostLaneUpTo400ms() {
        val s = LaneSmoother(holdMs = 400L)
        val l = lane(100f, 600f, 590f, 580f)
        s.smooth(listOf(l), 0L)
        assertEquals(listOf(l), s.smooth(emptyList(), 300L))
        assertEquals(0, s.smooth(emptyList(), 500L).size)
    }

    @Test
    fun holdOffByDefault() {
        val s = LaneSmoother()
        s.smooth(listOf(lane(100f, 600f, 590f)), 0L)
        assertEquals(0, s.smooth(emptyList(), 100L).size)
    }

    @Test
    fun lengthShrinksAtOnce() {
        val s = LaneSmoother(growRate = 0.3f)
        s.smooth(listOf(lane(100f, 600f, 590f, 580f, 570f, 560f, 550f, 540f, 530f, 520f, 510f, 500f)), 0L)
        val out = s.smooth(listOf(lane(100f, 600f, 590f, 580f, 570f, 560f, 550f)), 100L)
        assertEquals(550f, out[0].minOf { it.second }, 1e-4f)
    }

    @Test
    fun lengthGrowsSlowly() {
        val s = LaneSmoother(growRate = 0.3f)
        s.smooth(listOf(lane(100f, 600f, 590f, 580f, 570f, 560f, 550f)), 0L)
        val out = s.smooth(listOf(lane(100f, 600f, 590f, 580f, 570f, 560f, 550f, 540f, 530f, 520f, 510f, 500f)), 100L)
        assertEquals(540f, out[0].minOf { it.second }, 1e-4f)  // top = 550 + 0.3 * (500 - 550) = 535, keeps y >= 534.5
    }

    @Test
    fun neverExtendsBeyondModel() {
        val s = LaneSmoother(holdMs = 400L, growRate = 0.3f)
        s.smooth(listOf(lane(100f, 600f, 590f, 580f, 570f, 560f, 550f)), 0L)
        val input = lane(110f, 600f, 590f, 580f, 570f, 560f, 550f, 540f, 530f)
        val rows = input.map { it.second }.toSet()
        val out = s.smooth(listOf(input), 100L)
        assertTrue(out[0].all { it.second in rows })
    }
}
