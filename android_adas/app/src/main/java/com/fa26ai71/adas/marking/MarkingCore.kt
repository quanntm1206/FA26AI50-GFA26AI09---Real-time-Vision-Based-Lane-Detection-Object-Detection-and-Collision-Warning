package com.fa26ai71.adas.marking

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Kotlin port of the frozen Lane RV2/RV3 marking-type pipeline (C16 = C15 3-seed CNN ensemble + C4 multiplicity/colour
 * gate, tau 0.5, no paint veto):
 *  - [egoGeometry] / [sampleStrip]  = rv2.bdd_marking.ego_geometry / strip (vanishing row + 3.6 m lane width, S1-wide strip)
 *  - [normalise]                    = rv2.marking_cnn_v5.normalise
 *  - [decideAndPaint]               = rv3.fast_marking.decide_and_paint (== rv2.marking_v5.frame_decision_c2(track=True))
 *  - [frameDecision], [Voter]       = rv2.marking_cnn_v5.frame_decisions / vote
 * Equality with the Python reference is checked by MarkingCoreTest against golden files written by
 * scripts/lane/phone_marking_export.py. Research tool only, not a safety system.
 */
object MarkingConst {
    val XS = DoubleArray(101) { Math.round((5.0 + 0.2 * it) * 100.0) / 100.0 }            // m ahead, 5..25 step 0.2
    val OFFS_W = DoubleArray(51) { Math.round((-0.75 + 0.03 * it) * 1000.0) / 1000.0 }   // S1 strip lateral offsets
    val OFFS = DoubleArray(31) { Math.round((-0.45 + 0.03 * it) * 1000.0) / 1000.0 }     // C4 window offsets
    const val HALF = 15
    const val SIDE = 3
    const val W_MAX = 0.24
    const val LANE_W = 3.6
    const val ROWS = 101
    const val COLS = 51
    val CLASSES = listOf("solid" to "single", "solid" to "double", "broken" to "single", "broken" to "double", "mixed" to "double")
}

data class C4Params(val k: Double, val tMin: Double, val rho: Double, val doubleFrac: Double, val oSolid: Double, val gSolid: Double, val gBroken: Double) {
    companion object {
        /** dz_rv3_h3_bdd_20261003/h3_selection_v1.json params.c4 (frozen). */
        val FROZEN = C4Params(k = 3.0, tMin = 6.0, rho = 0.5, doubleFrac = 0.2, oSolid = 0.6, gSolid = 1.6, gBroken = 0.8)
    }
}

class Polyline(val u: DoubleArray, val y: DoubleArray)

data class EgoGeometry(val left: Int, val right: Int, val yVp: Double, val h: Double)

class Strip(val gray: Array<DoubleArray>, val yellow: Array<BooleanArray>, val xMin: Double, val xMax: Double)

data class C4Decision(val type: String?, val multiplicity: String?, val color: String?, val reason: String?)

data class MarkDecision(val type: String?, val multiplicity: String?, val color: String?, val reason: String?, val confidence: Double?)

object MarkingCore {
    // ---------------------------------------------------------------- numpy-compatible helpers
    /** np.median of a non-empty array. */
    fun median(v: DoubleArray): Double {
        val s = v.sortedArray(); val n = s.size
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    /** np.percentile(v, q) with linear interpolation. */
    fun percentile(v: DoubleArray, q: Double): Double {
        val s = v.sortedArray()
        val pos = q / 100.0 * (s.size - 1)
        val lo = kotlin.math.floor(pos).toInt(); val hi = min(lo + 1, s.size - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)
    }

    /** np.interp for increasing xp. */
    fun interp(x: Double, xp: DoubleArray, fp: DoubleArray): Double {
        if (x <= xp[0]) return fp[0]
        if (x >= xp[xp.size - 1]) return fp[fp.size - 1]
        var i = java.util.Arrays.binarySearch(xp, x)
        if (i >= 0) return fp[i]
        i = -i - 1
        val t = (x - xp[i - 1]) / (xp[i] - xp[i - 1])
        return fp[i - 1] + t * (fp[i] - fp[i - 1])
    }

    // ---------------------------------------------------------------- geometry (bdd_marking)
    /** u = a*y + b on the lower part of the polyline; null when too short. */
    fun nearFit(p: Polyline, H: Int): Pair<Double, Double>? {
        var m = BooleanArray(p.y.size) { p.y[it] >= 0.55 * H }
        if (m.count { it } < 2) {
            val p60 = percentile(p.y, 60.0)
            m = BooleanArray(p.y.size) { p.y[it] >= p60 }
        }
        val ys = p.y.filterIndexed { i, _ -> m[i] }; val us = p.u.filterIndexed { i, _ -> m[i] }
        if (ys.size < 2 || (ys.max() - ys.min()) < 10) return null
        val my = ys.average(); val mu = us.average()
        var sxy = 0.0; var sxx = 0.0
        for (i in ys.indices) { sxy += (ys[i] - my) * (us[i] - mu); sxx += (ys[i] - my) * (ys[i] - my) }
        val a = sxy / sxx
        return a to (mu - a * my)
    }

    fun egoGeometry(lanes: List<Polyline>, W: Int, H: Int): EgoGeometry? {
        data class Cand(val uBottom: Double, val a: Double, val b: Double, val idx: Int)
        val cands = mutableListOf<Cand>()
        lanes.forEachIndexed { i, ln ->
            if (ln.y.isEmpty() || ln.y.max() < 0.6 * H) return@forEachIndexed
            val fit = nearFit(ln, H) ?: return@forEachIndexed
            cands += Cand(fit.first * (H - 1) + fit.second, fit.first, fit.second, i)
        }
        val left = cands.filter { it.uBottom < W / 2.0 && it.a < 0 }
        val right = cands.filter { it.uBottom >= W / 2.0 && it.a > 0 }
        if (left.isEmpty() || right.isEmpty()) return null
        val L = left.reduce { x, y -> if (y.uBottom > x.uBottom) y else x }        // python max(): first of equal maxima
        val R = right.reduce { x, y -> if (y.uBottom < x.uBottom) y else x }
        if (R.a - L.a <= 1e-3) return null
        val yVp = (L.b - R.b) / (R.a - L.a)
        if (yVp < 0.25 * H || yVp > 0.65 * H) return null
        val h = MarkingConst.LANE_W / (R.a - L.a)
        if (h < 0.8 || h > 2.5) return null
        return EgoGeometry(L.idx, R.idx, yVp, h)
    }

    /**
     * S1-wide strip around [p]: gray (NaN outside the image / polyline range) + yellow mask, sampled at round-half-even pixel
     * coordinates. [gray] and [yellowPx] are row-major W*H planes (OpenCV BGR2GRAY values; yellow = H in 15..35 and S >= 10).
     */
    fun sampleStrip(gray: IntArray, yellowPx: BooleanArray, W: Int, H: Int, p: Polyline, yVp: Double, h: Double, f: Double): Strip =
        sampleWith(W, H, p, yVp, h, f) { i -> gray[i] to yellowPx[i] }

    /** Same strip straight from ARGB pixels; gray/yellow are computed only at the ~5k sampled pixels. */
    fun sampleStripArgb(argb: IntArray, W: Int, H: Int, p: Polyline, yVp: Double, h: Double, f: Double): Strip =
        sampleWith(W, H, p, yVp, h, f) { i ->
            val px = argb[i]; val r = (px shr 16) and 0xff; val g = (px shr 8) and 0xff; val b = px and 0xff
            ColorConv.gray(r, g, b) to ColorConv.isYellow(r, g, b)
        }

    private inline fun sampleWith(W: Int, H: Int, p: Polyline, yVp: Double, h: Double, f: Double, px: (Int) -> Pair<Int, Boolean>): Strip {
        val order = p.y.indices.sortedWith(compareBy({ p.y[it] }, { it }))
        val ysAll = order.map { p.y[it] }; val usAll = order.map { p.u[it] }
        val ys = ArrayList<Double>(); val us = ArrayList<Double>()
        for (i in ysAll.indices) if (i == 0 || ysAll[i] != ysAll[i - 1]) { ys += ysAll[i]; us += usAll[i] }   // np.unique: first
        val ya = ys.toDoubleArray(); val ua = us.toDoubleArray()
        val g = Array(MarkingConst.ROWS) { DoubleArray(MarkingConst.COLS) { Double.NaN } }
        val yl = Array(MarkingConst.ROWS) { BooleanArray(MarkingConst.COLS) }
        var xMin = Double.NaN; var xMax = Double.NaN
        for (r in 0 until MarkingConst.ROWS) {
            val row = yVp + f * h / MarkingConst.XS[r]
            val inside = row >= ya[0] && row <= ya[ya.size - 1] && row <= H - 1
            if (!inside) continue
            val x = MarkingConst.XS[r]
            if (xMin.isNaN() || x < xMin) xMin = x
            if (xMax.isNaN() || x > xMax) xMax = x
            val uc = interp(row, ya, ua)
            val scale = (row - yVp) / h
            for (c in 0 until MarkingConst.COLS) {
                val U = uc + MarkingConst.OFFS_W[c] * scale
                if (!(U >= 0 && U <= W - 1 && row >= 0 && row <= H - 1)) continue
                val ui = Math.rint(U).toInt(); val vi = Math.rint(row).toInt()
                val (gv, yv) = px(vi * W + ui)
                g[r][c] = gv.toDouble()
                yl[r][c] = yv
            }
        }
        return Strip(g, yl, xMin, xMax)
    }

    // ---------------------------------------------------------------- CNN input (marking_cnn_v5.normalise)
    /** -> FloatArray [2*101*51]: channel 0 robust per-row z (clip -5..10, 0 where invalid), channel 1 validity mask. */
    fun normalise(g: Array<DoubleArray>, xMax: Double): FloatArray {
        val R = MarkingConst.ROWS; val Cn = MarkingConst.COLS
        val out = FloatArray(2 * R * Cn)
        for (r in 0 until R) {
            val keepRow = !xMax.isNaN() && MarkingConst.XS[r] <= xMax
            val row = FloatArray(Cn) { if (keepRow) g[r][it].toFloat() else Float.NaN }
            val vals = row.filter { !it.isNaN() }
            var med = Float.NaN; var mad = Float.NaN
            if (vals.isNotEmpty()) {
                med = medianF(vals)
                mad = medianF(vals.map { abs(it - med) })
            }
            val scale = max(1.4826f * (if (mad.isNaN()) 1.0f else mad), 2.0f)
            val m0 = if (med.isNaN()) 0f else med
            for (c in 0 until Cn) {
                val v = row[c]
                if (v.isNaN()) continue
                out[r * Cn + c] = ((v - m0) / scale).coerceIn(-5f, 10f)
                out[R * Cn + r * Cn + c] = 1f
            }
        }
        return out
    }

    private fun medianF(v: List<Float>): Float {
        val s = v.sorted(); val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2f
    }

    // ---------------------------------------------------------------- C4 rule (marking_v5.detect_row / run_type, fast_marking)
    data class Stripe(val contrast: Double, val centre: Double, val i0: Int, val i1: Int)

    /** null = no evidence in this row; empty = evidence but no bar-shaped stripe. */
    fun detectRow(v: DoubleArray, prm: C4Params): List<Stripe>? {
        val n = v.size
        val valid = v.map { !it.isNaN() }
        if (valid.count { it } < 0.6 * n) return null
        val vv = v.filter { !it.isNaN() }.toDoubleArray()
        val bg = median(vv)
        val noise = max(1.4826 * median(DoubleArray(vv.size) { abs(vv[it] - bg) }), 1.0)
        val thr = max(prm.tMin, prm.k * noise)
        val above = BooleanArray(n) { valid[it] && (v[it] - bg) > thr }
        if (above.none { it }) return emptyList()
        val out = mutableListOf<Stripe>()
        var i = 0
        while (i < n) {
            if (!above[i]) { i++; continue }
            var j = i
            while (j + 1 < n && above[j + 1]) j++
            val i0 = i; val i1 = j
            i = j + 1
            if (i0 == 0 || i1 == n - 1) continue
            if ((i1 - i0 + 1) * 0.03 > MarkingConst.W_MAX + 1e-9) continue
            var peak = Double.NEGATIVE_INFINITY
            for (k in i0..i1) peak = max(peak, v[k])
            val contrast = peak - bg
            val left = (max(0, i0 - MarkingConst.SIDE) until i0).map { v[it] }.filter { !it.isNaN() }
            val right = ((i1 + 1) until min(n, i1 + 1 + MarkingConst.SIDE)).map { v[it] }.filter { !it.isNaN() }
            if (left.isEmpty() || right.isEmpty()) continue
            val lim = peak - 0.5 * contrast
            if (left.average() >= lim || right.average() >= lim) continue
            var sw = 0.0; var swx = 0.0
            for (k in i0..i1) { val w = max(if ((v[k] - bg).isNaN()) 0.0 else v[k] - bg, 0.0); sw += w; swx += MarkingConst.OFFS[k] * w }
            val centre = if (sw > 0) swx / sw else (i0..i1).map { MarkingConst.OFFS[it] }.average()
            out += Stripe(contrast, centre, i0, i1)
        }
        return out
    }

    fun runType(seq: BooleanArray, prm: C4Params): String? {
        if (seq.none { it }) return null
        val frac = seq.count { it }.toDouble() / seq.size
        val runs = mutableListOf<Pair<Boolean, Double>>()
        var cur = 0; var v: Boolean? = null
        for (b in seq) {
            if (b == v) cur++ else { if (v != null) runs += v to cur * 0.2; v = b; cur = 1 }
        }
        runs += v!! to cur * 0.2
        val inner = if (runs.size > 2) runs.subList(1, runs.size - 1) else emptyList()
        val gaps = inner.filter { !it.first }.map { it.second }
        val longest = gaps.maxOrNull() ?: 0.0
        val paintRuns = runs.filter { it.first && it.second >= 0.4 }
        if (frac >= prm.oSolid && longest < prm.gSolid) return "solid"
        if (paintRuns.size >= 2 && longest >= prm.gBroken) return "broken"
        return null
    }

    /** -> (C4 decision, paint fraction) exactly as rv3.fast_marking.decide_and_paint for status "ok". */
    fun decideAndPaint(g: Array<DoubleArray>, yl: Array<BooleanArray>, xMax: Double, prm: C4Params): Pair<C4Decision, Double?> {
        val nRows = MarkingConst.ROWS; val HALF = MarkingConst.HALF
        val mid = MarkingConst.COLS / 2
        var c = mid
        val cLo = max(HALF, mid - 10); val cHi = min(MarkingConst.COLS - 1 - HALF, mid + 10)
        val painted = BooleanArray(nRows); val evidence = BooleanArray(nRows)
        val left = BooleanArray(nRows); val right = BooleanArray(nRows)
        var two = 0
        var cl: Double? = null; var cr: Double? = null
        var ypx = 0; var npx = 0
        val finite = !xMax.isNaN() && !xMax.isInfinite()
        for (i in 0 until nRows) {
            val x = MarkingConst.XS[i]
            if (!finite || x > xMax) continue
            val w0 = c - HALF
            val window = DoubleArray(2 * HALF + 1) { g[i][w0 + it] }
            val stripes = detectRow(window, prm) ?: continue
            evidence[i] = true
            if (stripes.isEmpty()) continue
            val shift = (c - mid) * 0.03
            val main = stripes.reduce { a, b -> if (b.contrast > a.contrast) b else a }
            painted[i] = true
            for (k in (w0 + main.i0)..(w0 + main.i1)) if (yl[i][k]) ypx++
            npx += main.i1 - main.i0 + 1
            val second = stripes.filter { it !== main && it.contrast >= prm.rho * main.contrast && abs(it.centre - main.centre) in 0.10..0.45 }
            var target = main.centre
            if (second.isNotEmpty()) {
                val s2 = second.reduce { a, b -> if (b.contrast > a.contrast) b else a }
                target = 0.5 * (main.centre + s2.centre)
                val a = min(main.centre + shift, s2.centre + shift); val b = max(main.centre + shift, s2.centre + shift)
                two++
                left[i] = true; right[i] = true
                cl = if (cl == null) a else 0.8 * cl + 0.2 * a
                cr = if (cr == null) b else 0.8 * cr + 0.2 * b
            } else if (cl != null && cr != null) {
                if (abs(main.centre + shift - cl) <= abs(main.centre + shift - cr)) left[i] = true else right[i] = true
            }
            val step = Math.rint(target / 0.03).coerceIn(-1.0, 1.0).toInt()
            c = (c + step).coerceIn(cLo, cHi)
        }
        val nEv = evidence.count { it }
        val frac = if (finite && nEv > 0) painted.count { it }.toDouble() / nEv else null
        if (nEv * 0.2 < 10.0) return C4Decision(null, null, null, "SHORT_EVIDENCE") to frac
        if (painted.none { it }) return C4Decision(null, null, null, "NO_PAINT") to frac
        val ev = (0 until nRows).filter { evidence[it] }
        val mult = if (two >= prm.doubleFrac * painted.count { it }) "double" else "single"
        val t: String
        if (mult == "double") {
            val tl = runType(BooleanArray(ev.size) { left[ev[it]] }, prm)
            val tr = runType(BooleanArray(ev.size) { right[ev[it]] }, prm)
            if (tl == null || tr == null) return C4Decision(null, null, null, "TYPE_AMBIGUOUS") to frac
            t = if (tl == tr) tl else "mixed"
        } else {
            t = runType(BooleanArray(ev.size) { painted[ev[it]] }, prm) ?: return C4Decision(null, null, null, "TYPE_AMBIGUOUS") to frac
        }
        val color = if (npx > 0 && ypx.toDouble() / npx >= 0.4) "yellow" else "white"
        return C4Decision(t, mult, color, null) to frac
    }

    // ---------------------------------------------------------------- decision (frame_decisions)
    fun frameDecision(probs: FloatArray, c4: C4Decision, tau: Double): MarkDecision {
        var p = DoubleArray(probs.size) { probs[it].toDouble() }
        val m = if (c4.type != null) c4.multiplicity else null
        if (m != null) {
            p = DoubleArray(p.size) { if (MarkingConst.CLASSES[it].second == m) p[it] else 0.0 }
            val s = max(p.sum(), 1e-9)
            p = DoubleArray(p.size) { p[it] / s }
        }
        var j = 0
        for (i in p.indices) if (p[i] > p[j]) j = i
        if (p[j] < tau) return MarkDecision(null, null, null, "LOW_CONFIDENCE", p[j])
        val (t, mm) = MarkingConst.CLASSES[j]
        return MarkDecision(t, mm, if (c4.type != null) c4.color ?: "white" else "white", null, p[j])
    }
}

/** Causal 5-frame majority vote per boundary (marking_cnn_v5.vote). */
class Voter {
    private val hist = ArrayDeque<MarkDecision>()

    fun reset() = hist.clear()

    fun push(d: MarkDecision): MarkDecision {
        hist.addLast(d); if (hist.size > 5) hist.removeFirst()
        val votes = hist.mapNotNull { it.type }.groupingBy { it }.eachCount()
        if (votes.isEmpty()) return MarkDecision(null, null, null, d.reason, null)
        val top = votes.entries.sortedByDescending { it.value }
        if (top.size > 1 && top[0].value == top[1].value) return MarkDecision(null, null, null, "TYPE_CONFLICT", null)
        val last = hist.last { it.type == top[0].key }
        return MarkDecision(top[0].key, last.multiplicity, last.color, null, last.confidence)
    }
}
