package com.fa26ai71.adas.marking

import kotlin.math.exp

/**
 * Decoder of the row-anchor lane student (scripts/lane/ufldv2_student.py). Flat logits = loc [lanes, rows, grid] then
 * exist [lanes, rows, 2]. Row i sits at CULane y = (1 - i/(rows-1)) * (590 - 270) + 270 (the 72 CLRNet priors, i = 0 at
 * the bottom); grid cell k at CULane x = k * (1640 - 1) / (grid - 1). Per present row: argmax cell, then the
 * softmax-weighted mean cell over argmax +- 1. A lane is kept with >= [minPoints] present rows. Output: per lane slot
 * (left -> right) points (u, v) in CULane 1640x590 pixels, bottom -> top.
 */
object UfldV2Decoder {
    const val ORI_W = 1640.0
    const val ORI_H = 590.0
    const val CUT = 270.0

    fun rowY(i: Int, rows: Int): Double = (1.0 - i.toDouble() / (rows - 1)) * (ORI_H - CUT) + CUT

    fun decode(
        logits: FloatArray,
        lanes: Int = 4,
        rows: Int = 72,
        grid: Int = 100,
        minPoints: Int = 2,
    ): List<List<Pair<Double, Double>>> {
        val locN = lanes * rows * grid
        require(logits.size == locN + lanes * rows * 2) { "logits ${logits.size} != ${locN + lanes * rows * 2}" }
        val out = ArrayList<List<Pair<Double, Double>>>(lanes)
        for (l in 0 until lanes) {
            val pts = ArrayList<Pair<Double, Double>>()
            for (i in 0 until rows) {
                val e = locN + (l * rows + i) * 2
                if (logits[e + 1] <= logits[e]) continue
                val base = (l * rows + i) * grid
                var best = 0
                for (k in 1 until grid) if (logits[base + k] > logits[base + best]) best = k
                val lo = maxOf(0, best - 1)
                val hi = minOf(grid - 1, best + 1)
                val m = logits[base + best]
                var wSum = 0.0
                var kSum = 0.0
                for (k in lo..hi) {
                    val w = exp((logits[base + k] - m).toDouble())
                    wSum += w
                    kSum += w * k
                }
                pts.add(kSum / wSum * (ORI_W - 1) / (grid - 1) to rowY(i, rows))
            }
            if (pts.size >= minPoints) out.add(pts)
        }
        return out
    }
}
