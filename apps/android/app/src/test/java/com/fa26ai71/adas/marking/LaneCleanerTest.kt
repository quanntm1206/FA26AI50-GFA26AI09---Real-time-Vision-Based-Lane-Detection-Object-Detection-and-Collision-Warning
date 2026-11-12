package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LaneCleanerTest {
    private fun lane(vararg xs: Double, y0: Double = 590.0, dy: Double = 4.5) = xs.mapIndexed { i, x -> x to y0 - i * dy }

    @Test
    fun straightAndSteepPerspectiveLanesAreKept() {
        val steep = lane(0.0, 5.0, 10.0, 15.0, 20.0)
        val flat = lane(0.0, 23.0, 46.0, 69.0)          // 5.1 px / px of y: a side lane in perspective
        assertEquals(listOf(steep, flat), LaneCleaner.clean(listOf(steep, flat)))
    }

    @Test
    fun horizontalBarIsDroppedAndTheLaneBeyondKept() {
        // rows 0-5 on one line, rows 6-7 jump 200 px sideways (the bar), rows 8-9 back on the line
        val l = lane(800.0, 805.0, 810.0, 815.0, 820.0, 825.0, 1025.0, 1030.0, 830.0, 835.0)
        val out = LaneCleaner.clean(listOf(l))
        assertEquals(1, out.size)
        assertEquals(l.subList(0, 6) + l.subList(8, 10), out[0])
        assertTrue(out[0].zipWithNext().all { (a, b) -> kotlin.math.abs(a.first - b.first) < 30.0 })
    }

    @Test
    fun imageScaleUsesTheCulaneLimit() {
        // crop 1920x896: sx = 1920/1640, sy = 896/590; the bar of the test above, scaled, is still dropped
        val sx = 1920.0 / 1640.0; val sy = 896.0 / 590.0
        val l = lane(800.0, 805.0, 810.0, 815.0, 820.0, 825.0, 1025.0, 1030.0, 830.0, 835.0)
        val img = listOf(l.map { (x, y) -> (x * sx).toFloat() to (y * sy).toFloat() })
        val out = LaneCleaner.cleanImage(img, sx, sy)
        assertEquals(8, out[0].size)
    }

    @Test
    fun laneThatSwitchesLineForGoodKeepsTheLongerPart() {
        // rows 0-3 on x 800, rows 4-9 on x 1100 (switched to the next line and stayed)
        val l = lane(800.0, 802.0, 804.0, 806.0, 1100.0, 1102.0, 1104.0, 1106.0, 1108.0, 1110.0)
        assertEquals(listOf(l.subList(4, 10)), LaneCleaner.clean(listOf(l)))
    }

    @Test
    fun gapRowsAllowProportionallyLargerSteps() {
        // 4 missing rows (dy 22.5): a 100 px step is a lane in perspective (limit 30 + 6 * 22.5 = 165), not a bar
        val l = listOf(500.0 to 590.0, 600.0 to 567.5, 610.0 to 563.0)
        assertEquals(listOf(l), LaneCleaner.clean(listOf(l)))
    }

    @Test
    fun laneShorterThanMinPointsAfterCutIsDropped() {
        val l = lane(100.0, 400.0)   // a single sideways step: both runs have 1 point
        assertEquals(emptyList<List<Pair<Double, Double>>>(), LaneCleaner.clean(listOf(l)))
    }
}
