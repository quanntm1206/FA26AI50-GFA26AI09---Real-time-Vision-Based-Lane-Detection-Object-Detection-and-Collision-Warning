package com.fa26ai71.adas.proto.depth

import java.math.BigDecimal
import java.math.MathContext
import java.math.RoundingMode
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Python `repr(float)` (= `str(float)` on Python 3): the shortest digit string that round-trips, fixed notation when the decimal
 * exponent is in [-4, 15], else `d.ddde+XX`. Used for the camera key of dtt.v6.camera_key (np.round(x, 3).astype(str)).
 */
fun pyFloatStr(v: Double): String {
    if (v.isNaN()) return "nan"
    if (v.isInfinite()) return if (v > 0) "inf" else "-inf"
    if (v == 0.0) return if (1.0 / v < 0) "-0.0" else "0.0"
    val a = abs(v)
    val exact = BigDecimal(a)
    var r = exact.round(MathContext(17, RoundingMode.HALF_EVEN))
    for (prec in 1..17) {
        val c = exact.round(MathContext(prec, RoundingMode.HALF_EVEN))
        if (c.toDouble() == a) { r = c; break }
    }
    r = r.stripTrailingZeros()
    val digits = r.unscaledValue().toString()
    val exp10 = digits.length - 1 - r.scale()
    val decpt = exp10 + 1
    val body = if (exp10 in -4..15) {
        when {
            decpt <= 0 -> "0." + "0".repeat(-decpt) + digits
            decpt >= digits.length -> digits + "0".repeat(decpt - digits.length) + ".0"
            else -> digits.substring(0, decpt) + "." + digits.substring(decpt)
        }
    } else {
        val mant = if (digits.length == 1) digits else digits[0] + "." + digits.substring(1)
        val ae = abs(exp10)
        mant + "e" + (if (exp10 < 0) "-" else "+") + (if (ae < 10) "0$ae" else "$ae")
    }
    return if (v < 0) "-$body" else body
}

/** numpy `np.round(x, 3)`: rint(x * 1000) / 1000. */
internal fun npRound3(v: Double): Double = Math.rint(v * 1000.0) / 1000.0

/** dtt.v6.camera_key(fy, cy): "<fy rounded to 3 decimals>_<cy rounded to 3 decimals>" in Python float formatting. */
fun cameraKey(fy: Double, cy: Double): String = pyFloatStr(npRound3(fy)) + "_" + pyFloatStr(npRound3(cy))

/** One detection of the ladder (a row of the DataFrame of dtt.v12.ladder): box and intrinsics in pixels, prior class, camera key. */
internal data class LadderDet(
    val x1: Double, val y1: Double, val x2: Double, val y2: Double,
    val cls: String,
    val fx: Double, val fy: Double, val cy: Double,
    val imgW: Double, val imgH: Double,
    val camera: String,
)

/** dtt.v12.truncation (image-border truncation decides which cue may be trusted). */
internal object Truncation {
    const val CLEAN = 0
    const val SIDE = 1
    const val CUT = 2
    const val LEFT = 0
    const val RIGHT = 1
    const val TOP = 2
    const val BOTTOM = 3

    /** left, right, top, bottom edge within marginPx of the image border. */
    fun touchFlags(x1: Double, y1: Double, x2: Double, y2: Double, imgW: Double, imgH: Double, marginPx: Double): BooleanArray =
        booleanArrayOf(x1 <= marginPx, x2 >= imgW - marginPx, y1 <= marginPx, y2 >= imgH - marginPx)

    /** CUT (top or bottom contact), SIDE (left / right contact only), CLEAN. */
    fun group(f: BooleanArray): Int = when {
        f[TOP] || f[BOTTOM] -> CUT
        f[LEFT] || f[RIGHT] -> SIDE
        else -> CLEAN
    }

    /** Per-cue sigma multipliers; +inf = cue dropped. */
    class Multipliers(val h: Double, val gp: Double, val w: Double)

    fun cueMultipliers(f: BooleanArray, p: TruncParams): Multipliers {
        val tb = f[TOP] || f[BOTTOM]
        val lr = f[LEFT] || f[RIGHT]
        val h = if (tb) (if (p.recal) 1.0 else p.inflH) else 1.0
        val gp = if (f[BOTTOM]) Double.POSITIVE_INFINITY else 1.0
        val w = if (p.useWidth) (if (tb && !lr) p.inflW else Double.POSITIVE_INFINITY) else Double.POSITIVE_INFINITY
        return Multipliers(h, gp, w)
    }
}

/**
 * dtt.v12.ladder restricted to what mode "D4" with horizon source "cy" reaches (no numpy: one object at a time, plain lists):
 * cue_arrays, term, fuse, mode_depth, camera_offsets, self_calibrate. [offsets] are the ground-cue offsets in force (the P of
 * OnlineDepth): the asset's, updated by [selfCalibrate] from the asset's again (never cumulative), as ladder.self_calibrate(P0, ...).
 */
internal class LadderD4(private val p: D5Params) {
    private val lad = p.ladder
    private val m = lad.d4
    private val vV2m = m.cues.getValue("v2m")
    private val vSide = m.cues["v2m_side"] ?: vV2m
    private val vCut = m.cues["v2m_cut"] ?: vV2m
    private val vGpc = m.cues.getValue("gpc")
    private val vWid = m.cues["wid"] ?: vV2m

    var offsets: Map<String, Double> = m.offsets
        private set

    fun reset() { offsets = m.offsets }

    /** Raw cue distances of one box: zh (height), zgp (ground, offset-corrected), zw (width), truncation flags. */
    class Cues(val zh: Double, val zgp: Double, val zw: Double, val flags: BooleanArray)

    fun cueArrays(d: LadderDet, off: Map<String, Double>): Cues {
        val h = max(d.y2 - d.y1, 1.0)
        val w = max(d.x2 - d.x1, 1.0)
        val zh = d.fy * (lad.h1[d.cls] ?: Double.NaN) / h
        val dy = d.y2 - d.cy // horizon source "cy"
        val ok = dy > lad.gpMinPx
        var zgp = if (ok) d.fy * lad.camH / dy else Double.NaN
        zgp *= exp(-(off[d.camera] ?: 0.0))
        val flags = Truncation.touchFlags(d.x1, d.y1, d.x2, d.y2, d.imgW, d.imgH, m.trunc.marginPx)
        val zw = if (m.trunc.useWidth) d.fx * (lad.w1[d.cls] ?: Double.NaN) / w else Double.NaN
        return Cues(zh, zgp, zw, flags)
    }

    /** (bias-corrected Z, sigma_log) of one cue (term of the ladder with a single object). */
    fun term(z: Double, c: CueParams): Pair<Double, Double> {
        val zc = z * exp(-c.bias)
        val ok = zc.isFinite() && zc > 0
        val s = max(c.a + c.b * (if (ok) zc else 1.0), c.sigmaMin)
        return zc to s
    }

    /** Inverse-variance fusion in log space of the (zc, sigma) terms with per-cue sigma multipliers; Z = NaN when every cue is absent. */
    fun fuse(terms: List<Pair<Double, Double>>, mults: List<Double>): Pair<Double, Double> {
        var num = 0.0
        var den = 0.0
        for (i in terms.indices) {
            val (zc, s) = terms[i]
            val mu = mults[i]
            val ok = zc.isFinite() && zc > 0 && mu.isFinite() && s.isFinite()
            val sm = (if (ok) s else 1.0) * (if (ok) mu else 1.0)
            val w = if (ok) 1.0 / (sm * sm) else 0.0
            num += w * ln(if (ok) zc else 1.0)
            den += w
        }
        return if (den > 0) exp(num / den) to 1.0 / sqrt(den) else Double.NaN to Double.NaN
    }

    /** (Z, sigma_log) of rung D4 of one box (ladder.mode_depth). */
    fun depth(d: LadderDet): Pair<Double, Double> {
        val c = cueArrays(d, offsets)
        val t = m.trunc
        val mu = Truncation.cueMultipliers(c.flags, t)
        val hp = if (t.recal) when (Truncation.group(c.flags)) { Truncation.SIDE -> vSide; Truncation.CUT -> vCut; else -> vV2m } else vV2m
        val th = term(c.zh, hp)
        val tg = term(c.zgp, vGpc)
        val tw = term(c.zw, vWid)
        var (z, s) = fuse(listOf(th, tg, tw), listOf(mu.h, mu.gp, mu.w))
        if (!z.isFinite()) { // every cue dropped: keep the height cue so that a depth is always returned
            z = th.first
            s = th.second * (if (mu.h.isFinite()) mu.h else 1.0)
        }
        return z to s
    }

    /**
     * ladder.camera_offsets for mode D4: camera -> median ln(ground cue / V2-M) over its usable detections (box at least minBoxH tall,
     * neither top nor bottom edge cut), 0 for a camera with fewer than minDets usable detections.
     */
    fun cameraOffsets(dets: List<LadderDet>, minDets: Int, minBoxH: Double = MIN_BOX_H_PX): Map<String, Double> {
        val byCamera = LinkedHashMap<String, MutableList<Double>>()
        for (d in dets) {
            val c = cueArrays(d, emptyMap()) // raw ground cue (offset 0)
            val use = (d.y2 - d.y1) >= minBoxH && !c.flags[Truncation.TOP] && !c.flags[Truncation.BOTTOM]
            byCamera.getOrPut(d.camera) { ArrayList() }.add(if (use) ln(c.zgp / c.zh) else Double.NaN)
        }
        return byCamera.mapValues { (_, v) -> if (v.count { it.isFinite() } >= minDets) nanMedian(v) else 0.0 }
    }

    /** ladder.self_calibrate(P0, dets, min_dets): offsets of the cameras seen in dets replace the asset's. */
    fun selfCalibrate(dets: List<LadderDet>, minDets: Int) {
        val o = LinkedHashMap(m.offsets)
        o.putAll(cameraOffsets(dets, minDets))
        offsets = o
    }

    companion object {
        /** ladder.MIN_BOX_H_PX: detections used for the camera offset need a box at least this tall. */
        const val MIN_BOX_H_PX = 25.0

        /** np.nanmedian: NaN excluded, mean of the two middle values for an even count, NaN for none. */
        fun nanMedian(v: List<Double>): Double {
            val s = v.filter { !it.isNaN() }.sorted()
            val n = s.size
            return when {
                n == 0 -> Double.NaN
                n % 2 == 1 -> s[n / 2]
                else -> (s[n / 2 - 1] + s[n / 2]) / 2.0
            }
        }
    }
}
