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

    // ---- amendment 5 (SD): window = cells each side of the argmax in the softmax-weighted mean

    private val cellStep = 1639.0 / 99

    /** Lane 0, rows 0 and 1 present with loc = -30 everywhere except the given cell -> logit values (argmax = the cell of value 0). */
    private fun handRow(values: Map<Int, Float>): FloatArray {
        val a = empty()
        for (r in 0 until 2) {
            val base = r * grid
            for (k in 0 until grid) a[base + k] = -30f
            for ((k, v) in values) a[base + k] = v
            val e = lanes * rows * grid + r * 2
            a[e] = -5f; a[e + 1] = 5f
        }
        return a
    }

    // softmax weights around the argmax 20: 17 .5, 18 .25, 19 .5, 20 1, 21 1/3, 22 .1, 23 .05
    private val asymmetric = mapOf(
        17 to -0.6931472f, 18 to -1.3862944f, 19 to -0.6931472f, 20 to 0f, 21 to -1.0986123f, 22 to -2.3025851f, 23 to -2.9957323f,
    )

    @Test
    fun window1IsTheDefaultAndBitIdentical() {
        val a = handRow(asymmetric)
        assertEquals(1, UfldV2Decoder.defaultWindow)
        assertEquals(UfldV2Decoder.decode(a, window = 1), UfldV2Decoder.decode(a))
        // cells 19 .5, 20 1, 21 1/3: (9.5 + 20 + 7) / 1.83333 = 19.90909
        assertEquals(19.90909, UfldV2Decoder.decode(a)[0][0].first / cellStep, 1e-3)
    }

    @Test
    fun window2WidensTheMeanToTwoCellsEachSide() {
        val out = UfldV2Decoder.decode(handRow(asymmetric), window = 2)
        assertEquals(1, out.size)
        assertEquals(2, out[0].size)
        // cells 18 .25, 19 .5, 20 1, 21 1/3, 22 .1: (4.5 + 9.5 + 20 + 7 + 2.2) / 2.18333 = 19.78626
        assertEquals(19.78626, out[0][0].first / cellStep, 1e-3)
        assertEquals(19.78626, out[0][1].first / cellStep, 1e-3)
        assertEquals(590.0, out[0][0].second, 1e-9)
    }

    @Test
    fun window3AddsCells17And23() {
        val x = UfldV2Decoder.decode(handRow(asymmetric), window = 3)[0][0].first
        // + 17 .5, 23 .05: 52.85 / 2.73333 = 19.33537
        assertEquals(19.33537, x / cellStep, 1e-3)
    }

    @Test
    fun windowIsClampedAtTheGridEdge() {
        val a = handRow(mapOf(0 to 0f, 1 to -0.6931472f, 2 to -1.3862944f, 3 to -2.0794415f))
        // window 2: (1 * .5 + 2 * .25) / 1.75 = 0.571429; window 3 adds cell 3 (.125): 1.375 / 1.875 = 0.733333
        assertEquals(0.571429, UfldV2Decoder.decode(a, window = 2)[0][0].first / cellStep, 1e-3)
        assertEquals(0.733333, UfldV2Decoder.decode(a, window = 3)[0][0].first / cellStep, 1e-3)
        // a window wider than the grid is the whole row, not an index error
        assertEquals(2, UfldV2Decoder.decode(a, window = 500)[0].size)
    }

    @Test
    fun sharpPeakIsTheSameForEveryWindow() {
        val a = empty()
        for (r in 0 until 10) setRow(a, 1, r, 50)
        val w1 = UfldV2Decoder.decode(a, window = 1)[0].map { it.first }
        for (w in 2..3) {
            val ww = UfldV2Decoder.decode(a, window = w)[0].map { it.first }
            for (i in w1.indices) assertEquals(w1[i], ww[i], 1e-2)
        }
    }

    @Test
    fun defaultWindowIsUsedWhenNoWindowIsPassed() {
        val a = handRow(asymmetric)
        try {
            UfldV2Decoder.defaultWindow = 2
            assertEquals(UfldV2Decoder.decode(a, window = 2), UfldV2Decoder.decode(a))
        } finally {
            UfldV2Decoder.defaultWindow = 1
        }
        assertEquals(UfldV2Decoder.decode(a, window = 1), UfldV2Decoder.decode(a))
    }

    @Test(expected = IllegalArgumentException::class)
    fun windowBelowOneIsRejected() {
        UfldV2Decoder.decode(empty(), window = 0)
    }
}
