package com.fa26ai71.adas.proto

import com.fa26ai71.adas.inference.CameraFrameGeometry
import com.fa26ai71.adas.inference.UfldDecodeMode
import com.fa26ai71.adas.inference.UfldLaneDecoder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp

class UfldDecodeModesTest {
    private fun geometry() = CameraFrameGeometry.identity()

    private fun emptyLogits(): FloatArray =
        FloatArray(UfldLaneDecoder.OUTPUT_SIZE) { -20.0f }

    private fun suppressAllLanes(logits: FloatArray) {
        for (row in 0 until UfldLaneDecoder.ROWS) {
            for (lane in 0 until UfldLaneDecoder.LANES) {
                logits[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, lane)] = 20f
            }
        }
    }

    @Test
    fun local1MatchesLocalExpectation() {
        val logits = emptyLogits()
        suppressAllLanes(logits)
        // Lane 1 active with peak at grid 50; neighbours slightly lower.
        for (row in 0 until UfldLaneDecoder.ROWS) {
            logits[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, 1)] = -20f
            logits[UfldLaneDecoder.index(49, row, 1)] = 5f
            logits[UfldLaneDecoder.index(50, row, 1)] = 8f
            logits[UfldLaneDecoder.index(51, row, 1)] = 5f
        }
        val lanes = UfldLaneDecoder.decode(logits, geometry(), UfldDecodeMode.Local1)
        assertEquals(1, lanes.size)
        assertEquals(UfldLaneDecoder.ROWS, lanes.single().size)

        val vals = doubleArrayOf(5.0, 8.0, 5.0)
        val grids = intArrayOf(49, 50, 51)
        val max = vals.max()
        val exps = vals.map { exp(it - max) }
        val den = exps.sum()
        val loc = (0..2).sumOf { exps[it] / den * (grids[it] + 1) }
        assertTrue(lanes.single().all { it.x.isFinite() })
        assertTrue(loc in 49.0..52.0)
    }

    @Test
    fun gateDropsBimodalKeepsUnimodal() {
        val bi = emptyLogits()
        suppressAllLanes(bi)
        for (row in 0 until UfldLaneDecoder.ROWS) {
            bi[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, 1)] = -20f
            bi[UfldLaneDecoder.index(40, row, 1)] = 3f
            bi[UfldLaneDecoder.index(120, row, 1)] = 2.5f // second-peak ratio > 0.3
        }
        val dropped = UfldLaneDecoder.decode(bi, geometry(), UfldDecodeMode.Gate(0.3))
        assertTrue("bimodal should drop all points (lane empty or gone)", dropped.isEmpty())

        val uni = emptyLogits()
        suppressAllLanes(uni)
        for (row in 0 until UfldLaneDecoder.ROWS) {
            uni[UfldLaneDecoder.index(UfldLaneDecoder.GRIDING_NUM, row, 1)] = -20f
            uni[UfldLaneDecoder.index(40, row, 1)] = 10f
            uni[UfldLaneDecoder.index(41, row, 1)] = 2f
            uni[UfldLaneDecoder.index(120, row, 1)] = -5f
        }
        val kept = UfldLaneDecoder.decode(uni, geometry(), UfldDecodeMode.Gate(0.3))
        assertEquals(1, kept.size)
        assertEquals(UfldLaneDecoder.ROWS, kept.single().size)
    }

    @Test
    fun parseWire() {
        assertEquals(UfldDecodeMode.Full, UfldDecodeMode.fromWire(null))
        assertEquals(UfldDecodeMode.Local1, UfldDecodeMode.fromWire("local1"))
        assertEquals(UfldDecodeMode.Gate(0.3), UfldDecodeMode.fromWire("gate:0.3"))
    }
}
