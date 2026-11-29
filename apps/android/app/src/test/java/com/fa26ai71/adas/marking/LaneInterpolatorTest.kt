package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Test

class LaneInterpolatorTest {
    private fun lane(x: Float, vararg ys: Float) = ys.map { x to it }

    @Test
    fun emptyAndSingle() {
        val ip = LaneInterpolator()
        assertEquals(emptyList<List<Pair<Float, Float>>>(), ip.at(0L))
        val r = listOf(lane(100f, 600f, 590f))
        ip.push(r, 0L)
        assertEquals(r, ip.at(500L))
    }

    @Test
    fun halfwayBetweenResults() {
        val ip = LaneInterpolator()
        ip.push(listOf(lane(100f, 600f, 590f)), 0L)
        ip.push(listOf(lane(140f, 600f, 590f)), 100L)
        val out = ip.at(150L)
        assertEquals(listOf(120f to 600f, 120f to 590f), out[0])
    }

    @Test
    fun clampsAfterInterval() {
        val ip = LaneInterpolator()
        ip.push(listOf(lane(100f, 600f, 590f)), 0L)
        ip.push(listOf(lane(140f, 600f, 590f)), 100L)
        assertEquals(listOf(140f to 600f, 140f to 590f), ip.at(250L)[0])
    }

    @Test
    fun unmatchedNewLaneShownAsIs() {
        val ip = LaneInterpolator()
        ip.push(listOf(lane(100f, 600f, 590f)), 0L)
        val far = lane(500f, 600f, 590f)
        ip.push(listOf(far), 100L)
        assertEquals(listOf(far), ip.at(150L))
    }

    @Test
    fun oldOnlyLaneDropped() {
        val ip = LaneInterpolator()
        ip.push(listOf(lane(100f, 600f, 590f), lane(500f, 600f, 590f)), 0L)
        ip.push(listOf(lane(140f, 600f, 590f)), 100L)
        val out = ip.at(150L)
        assertEquals(1, out.size)
        assertEquals(120f, out[0][0].first, 1e-4f)
    }
}
