package com.fa26ai71.adas.marking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** lane_exist_margin (amendment 11 A1); same cases as tests/phone/test_exist_margin.py (lane_mirror.decode_ufldv2). */
class UfldV2DecoderExistMarginTest {
    private val lanes = 4
    private val rows = 72
    private val grid = 100

    private fun logits(on: IntRange, soft: List<Int>, softGap: Float = -0.5f, cellOf: (Int) -> Int = { 40 }): FloatArray {
        val a = FloatArray(lanes * rows * grid + lanes * rows * 2) { -3f }
        val ex = lanes * rows * grid
        for (j in 0 until lanes * rows) { a[ex + 2 * j] = 4f; a[ex + 2 * j + 1] = -4f }
        for (i in 0 until rows) a[(1 * rows + i) * grid + cellOf(i)] = 6f
        for (i in on) { val e = ex + (1 * rows + i) * 2; a[e] = -2f; a[e + 1] = 2f }
        for (i in soft) { val e = ex + (1 * rows + i) * 2; a[e] = 0f; a[e + 1] = softGap }
        return a
    }

    @Test
    fun marginZeroIsTheOldDecoder() {
        val a = logits(0 until 20, (20 until 40).toList())
        assertEquals(UfldV2Decoder.decode(a, window = 1, existMargin = 0.0), UfldV2Decoder.decode(a, window = 1))
        assertEquals(20, UfldV2Decoder.decode(a, window = 1, existMargin = 0.0)[0].size)
    }

    @Test
    fun marginExtendsAContinuousLaneOnly() {
        val a = logits(0 until 20, (20 until 40).toList())
        assertEquals(40, UfldV2Decoder.decode(a, window = 1, existMargin = 1.0)[0].size)
        assertEquals(20, UfldV2Decoder.decode(a, window = 1, existMargin = 0.4)[0].size)
        assertEquals(20, UfldV2Decoder.decode(logits(0 until 20, listOf(23, 24, 25)), window = 1, existMargin = 1.0)[0].size)
        val jump = logits(0 until 20, (20 until 30).toList(), cellOf = { if (it < 20) 40 else 50 })
        assertEquals(20, UfldV2Decoder.decode(jump, window = 1, existMargin = 1.0)[0].size)
        assertTrue(UfldV2Decoder.decode(logits(IntRange.EMPTY, (0 until 30).toList()), window = 1, existMargin = 1.0).isEmpty())
    }
}
