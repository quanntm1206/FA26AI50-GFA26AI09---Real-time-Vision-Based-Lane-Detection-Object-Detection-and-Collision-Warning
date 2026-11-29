package com.fa26ai71.adas.marking

import kotlin.math.exp

/**
 * Decoder of the row-anchor lane student (scripts/lane/ufldv2_student.py). Flat logits = loc [lanes, rows, grid] then
 * exist [lanes, rows, 2]. Row i sits at CULane y = (1 - i/(rows-1)) * (590 - 270) + 270 (the 72 CLRNet priors, i = 0 at
 * the bottom); grid cell k at CULane x = k * (1640 - 1) / (grid - 1). Per present row: argmax cell, then the
 * softmax-weighted mean cell over argmax +- [window] cells (amendment 5, SD: 1 = the original decoder, 2 / 3 = wider sub-cell
 * window; clamped to the grid). A lane is kept with >= [minPoints] present rows. Output: per lane slot
 * (left -> right) points (u, v) in CULane 1640x590 pixels, bottom -> top. Mirrored in scripts/phone/lane_mirror.py (decode_ufldv2).
 */
object UfldV2Decoder {
    const val ORI_W = 1640.0
    const val ORI_H = 590.0
    const val CUT = 270.0

    /**
     * Window of a [decode] call that does not pass one (the lane runtimes call `decode(logits, grid = grid)`). 1 = bit-identical to the
     * decoder before amendment 5; AdasPipeline.setLaneWindow sets it from the `lane_window` extra (1 | 2 | 3) for the whole process.
     */
    @Volatile
    var defaultWindow: Int = 1

    /**
     * Exist margin of a [decode] call that does not pass one (amendment 11 A1, `lane_exist_margin`; AdasPipeline.setLaneExistMargin).
     * 0 = bit-identical to the decoder before A1.
     */
    @Volatile
    var defaultExistMargin: Double = 0.0

    /** A1: a margin row needs a kept row at most this many rows below it whose argmax cell is within [CONT_CELLS] cells. */
    const val CONT_ROWS = 2
    const val CONT_CELLS = 3

    fun rowY(i: Int, rows: Int): Double = (1.0 - i.toDouble() / (rows - 1)) * (ORI_H - CUT) + CUT

    private fun argmax(logits: FloatArray, base: Int, grid: Int): Int {
        var best = 0
        for (k in 1 until grid) if (logits[base + k] > logits[base + best]) best = k
        return best
    }

    fun decode(
        logits: FloatArray,
        lanes: Int = 4,
        rows: Int = 72,
        grid: Int = 100,
        minPoints: Int = 2,
        window: Int = defaultWindow,
        existMargin: Double = defaultExistMargin,
    ): List<List<Pair<Double, Double>>> {
        require(window >= 1) { "window $window" }
        val locN = lanes * rows * grid
        require(logits.size == locN + lanes * rows * 2) { "logits ${logits.size} != ${locN + lanes * rows * 2}" }
        val out = ArrayList<List<Pair<Double, Double>>>(lanes)
        for (l in 0 until lanes) {
            val pts = ArrayList<Pair<Double, Double>>()
            var lastI = -1
            var lastBest = -1
            for (i in 0 until rows) {
                val e = locN + (l * rows + i) * 2
                val base = (l * rows + i) * grid
                if (logits[e + 1] <= logits[e]) {
                    // A1: a row just under the exist decision is kept when it continues the lane below it (rows walked bottom -> top)
                    if (existMargin <= 0.0 || !(logits[e + 1].toDouble() - logits[e].toDouble() > -existMargin) || lastI < 0 ||
                        i - lastI > CONT_ROWS) continue
                    if (kotlin.math.abs(argmax(logits, base, grid) - lastBest) > CONT_CELLS) continue
                }
                val best = argmax(logits, base, grid)
                lastI = i
                lastBest = best
                val lo = maxOf(0, best - window)
                val hi = minOf(grid - 1, best + window)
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
