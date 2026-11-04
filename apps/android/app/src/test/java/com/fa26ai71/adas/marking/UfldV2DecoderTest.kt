package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class UfldV2DecoderTest {
    private val lanes = 4
    private val rows = 72
    private val grid = 100

    private fun empty() = FloatArray(lanes * rows * grid + lanes * rows * 2).also { a ->
        // all rows absent by default
        for (j in 0 until lanes * rows) { a[lanes * rows * grid + 2 * j] = 5f; a[lanes * rows * grid + 2 * j + 1] = -5f }
    }

    private fun setRow(a: FloatArray, lane: Int, row: Int, cell: Int, peak: Float = 10f) {
        val base = (lane * rows + row) * grid
        a[base + cell] = peak
        val e = lanes * rows * grid + (lane * rows + row) * 2
        a[e] = -5f; a[e + 1] = 5f
    }

    @Test
    fun rowAnchorsMatchClrnetPriors() {
        assertEquals(590.0, UfldV2Decoder.rowY(0, rows), 1e-9)
        assertEquals(270.0, UfldV2Decoder.rowY(rows - 1, rows), 1e-9)
    }

    @Test
    fun decodesCellCentreBottomToTopAndDropsShortLanes() {
        val a = empty()
        for (r in 0 until 10) setRow(a, 1, r, 50)
        setRow(a, 2, 0, 10) // single point -> dropped
        val out = UfldV2Decoder.decode(a)
        assertEquals(1, out.size)
        val ln = out[0]
        assertEquals(10, ln.size)
        assertEquals(50 * 1639.0 / 99, ln[0].first, 1e-3) // sharp peak: neighbours ~exp(-10)
        assertTrue(ln.zipWithNext().all { (p, q) -> q.second < p.second }) // bottom -> top
    }

    @Test
    fun softExpectationBetweenTwoEqualCells() {
        val a = empty()
        for (r in 0 until 3) { setRow(a, 0, r, 20); a[(0 * rows + r) * grid + 21] = 10f }
        val x = UfldV2Decoder.decode(a)[0][0].first
        assertEquals(20.5 * 1639.0 / 99, x, 1e-2)
    }
}
