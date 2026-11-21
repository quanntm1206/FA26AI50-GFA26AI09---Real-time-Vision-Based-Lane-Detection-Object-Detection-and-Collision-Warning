package com.fa26ai71.adas.proto.depth

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Port of dtt.ttc_kf.ScaleEKF (linear=False), dtt.v11.ttc_depth.HybridEKF / meas_sigma and dtt.v12.ladder.TrackDepth (D5), double
// precision. Standalone: the app's ScaleEkf in TtcFilters.kt is a different filter and is not touched.

private fun mat(n: Int) = Array(n) { DoubleArray(n) }

private fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>): Array<DoubleArray> {
    val n = a.size
    val c = mat(n)
    for (i in 0 until n) for (j in 0 until n) {
        var s = 0.0
        for (k in 0 until n) s += a[i][k] * b[k][j]
        c[i][j] = s
    }
    return c
}

private fun transpose(a: Array<DoubleArray>): Array<DoubleArray> {
    val n = a.size
    val t = mat(n)
    for (i in 0 until n) for (j in 0 until n) t[j][i] = a[i][j]
    return t
}

/** a - outer(k, row). */
private fun subOuter(a: Array<DoubleArray>, k: DoubleArray, row: DoubleArray): Array<DoubleArray> {
    val n = a.size
    val c = mat(n)
    for (i in 0 until n) for (j in 0 until n) c[i][j] = a[i][j] - k[i] * row[j]
    return c
}

/** v @ a (row vector times matrix). */
private fun vecMat(v: DoubleArray, a: Array<DoubleArray>): DoubleArray {
    val n = a.size
    return DoubleArray(n) { j ->
        var s = 0.0
        for (i in 0 until n) s += v[i] * a[i][j]
        s
    }
}

private fun dot(a: DoubleArray, b: DoubleArray): Double {
    var s = 0.0
    for (i in a.indices) s += a[i] * b[i]
    return s
}

/** ttc_depth.C_P0: prior std of the unknown offset c (ln units) when the first frame has no depth measurement. */
private const val C_P0 = 10.0

/** ttc_depth.meas_sigma: std of an ln Z measurement hypot(kappa * sigma_head, floor); NaN sigma_head -> NaN (unusable). */
fun measSigma(sigmaHead: Double?, kappa: Double, floor: Double): Double {
    val s = sigmaHead ?: Double.NaN
    if (!s.isFinite() || s <= 0) return Double.NaN
    return hypot(kappa * s, floor)
}

/** Output of one filter step (ttc_kf.ScaleEKF._out): r = 1/TTC (1/s), its std, number of frames in the track filter, status. */
data class EkfOut(val r: Double, val sigmaR: Double, val age: Int, val status: String)

/** dtt.ttc_kf.ScaleEKF with linear=False: state [l, r], l = ln box scale, r = 1/TTC. */
open class ScaleEkfPy(protected val p: KfParams) {
    var x: DoubleArray? = null
        protected set
    var pm: Array<DoubleArray>? = null
        protected set
    var t: Double? = null
        protected set
    var skips = 0
        protected set
    var age = 0
        protected set

    protected fun initState(t: Double, m: Double) {
        x = doubleArrayOf(m, 0.0)
        pm = arrayOf(doubleArrayOf(p.sigmaL0 * p.sigmaL0, 0.0), doubleArrayOf(0.0, p.sigmaR0 * p.sigmaR0))
        this.t = t
        skips = 0
        age = 1
    }

    /** ScaleEKF._sa: relative acceleration std from the distance hint. */
    protected fun sa(zHint: Double): Double = min(max(p.sigmaA / max(zHint, 1.0), p.saMin), p.saMax)

    /** ScaleEKF process noise Q = sa^2 [[T^4/4, T^3/2], [T^3/2, T^2]]. */
    protected fun q2(sa: Double, tt: Double): Array<DoubleArray> {
        val s2 = sa * sa
        return arrayOf(
            doubleArrayOf(s2 * (Math.pow(tt, 4.0) / 4), s2 * (Math.pow(tt, 3.0) / 2)),
            doubleArrayOf(s2 * (Math.pow(tt, 3.0) / 2), s2 * Math.pow(tt, 2.0)),
        )
    }

    open fun step(t: Double, w: Double, h: Double, zHint: Double, heightOnly: Boolean): EkfOut {
        val se = p.sigmaE
        val m: Double
        val rr: Double
        if (heightOnly || w <= 1) {
            m = ln(h); rr = 2 * se * se / (h * h)
        } else {
            m = 0.5 * (ln(w) + ln(h)); rr = se * se * (1 / (w * w) + 1 / (h * h)) / 2
        }
        val tPrev = this.t
        if (x == null || tPrev == null || (t - tPrev) > p.maxGapS) {
            initState(t, m)
            return out("init")
        }
        val tt = t - tPrev
        val l = x!![0]
        val r = x!![1]
        val rT = min(r * tt, p.maxRT)
        val xp = doubleArrayOf(l - ln(1 - rT), r / (1 - rT))
        val f = arrayOf(doubleArrayOf(1.0, tt / (1 - rT)), doubleArrayOf(0.0, 1 / ((1 - rT) * (1 - rT))))
        val q = q2(sa(zHint), tt)
        val pp = mul(mul(f, pm!!), transpose(f))
        for (i in 0..1) for (j in 0..1) pp[i][j] += q[i][j]
        this.t = t
        val nu = m - xp[0]
        val s = pp[0][0] + rr
        if (abs(nu) > ln(p.maxJump)) { // box jumped (occlusion / ID switch): restart the track filter
            initState(t, m)
            return out("reinit_jump")
        }
        if (nu * nu / s > p.gateNis) {
            x = xp; pm = pp
            skips += 1
            if (skips > p.maxSkips) {
                initState(t, m)
                return out("reinit_skips")
            }
            age += 1
            return out("gated")
        }
        val k = doubleArrayOf(pp[0][0] / s, pp[1][0] / s)
        x = doubleArrayOf(xp[0] + k[0] * nu, xp[1] + k[1] * nu)
        pm = subOuter(pp, k, pp[0])
        skips = 0
        age += 1
        return out("update")
    }

    protected open fun out(status: String): EkfOut {
        val xx = x!!
        return EkfOut(xx[1], sqrt(max(pm!![1][1], 0.0)), age, status)
    }
}

/**
 * dtt.v11.ttc_depth.HybridEKF: ScaleEKF [l, r] plus a track-constant offset c with ln Z = c - l. Two measurements per frame: the box
 * scale (as EKF-h) and ln Z of the depth cue. [x3] / [p3] are the full state [l, r, c] and covariance; x / pm hold the [l, r] block.
 */
class HybridEkf(p: KfParams) : ScaleEkfPy(p) {
    var x3: DoubleArray? = null
        private set
    var p3: Array<DoubleArray>? = null
        private set

    /** x3 = [l, r, c]. With a depth measurement c0 = l0 + ln Z (var P_ll + sz^2, cov(l, c) = P_ll); without one c is vague. */
    private fun init3(t: Double, m: Double, logZ: Double?, sz: Double?) {
        initState(t, m)
        val pp = mat(3)
        val p2 = pm!!
        for (i in 0..1) for (j in 0..1) pp[i][j] = p2[i][j]
        val c0: Double
        if (logZ != null && sz != null) {
            c0 = m + logZ
            pp[2][2] = sz * sz + p2[0][0]
            pp[0][2] = p2[0][0]
            pp[2][0] = p2[0][0]
        } else {
            c0 = m
            pp[2][2] = C_P0 * C_P0
        }
        x3 = doubleArrayOf(m, 0.0, c0)
        p3 = pp
    }

    /** The base 5-argument step is not used by HybridEKF (it needs the depth measurement arguments). */
    override fun step(t: Double, w: Double, h: Double, zHint: Double, heightOnly: Boolean): EkfOut =
        step(t, w, h, zHint, heightOnly, null, null)

    fun step(t: Double, w: Double, h: Double, zHint: Double, heightOnly: Boolean, logZ: Double?, sigmaZ: Double?): EkfOut {
        val se = p.sigmaE
        val m: Double
        val rr: Double
        if (heightOnly || w <= 1) {
            m = ln(h); rr = 2 * se * se / (h * h)
        } else {
            m = 0.5 * (ln(w) + ln(h)); rr = se * se * (1 / (w * w) + 1 / (h * h)) / 2
        }
        val zok = logZ != null && sigmaZ != null && logZ.isFinite() && sigmaZ.isFinite() && sigmaZ > 0
        val lz = if (zok) logZ else null
        val sz = if (zok) sigmaZ else null
        val tPrev = this.t
        if (x3 == null || tPrev == null || (t - tPrev) > p.maxGapS) {
            init3(t, m, lz, sz)
            return out("init")
        }
        val tt = t - tPrev
        val l = x3!![0]
        val r = x3!![1]
        val c = x3!![2]
        val rT = min(r * tt, p.maxRT)
        val xp = doubleArrayOf(l - ln(1 - rT), r / (1 - rT), c)
        val f = mat(3)
        f[0][0] = 1.0; f[0][1] = tt / (1 - rT)
        f[1][1] = 1 / ((1 - rT) * (1 - rT))
        f[2][2] = 1.0
        val q2m = q2(sa(zHint), tt)
        val pp = mul(mul(f, p3!!), transpose(f))
        for (i in 0..1) for (j in 0..1) pp[i][j] += q2m[i][j]
        this.t = t
        val nu = m - xp[0]
        val s = pp[0][0] + rr
        if (abs(nu) > ln(p.maxJump)) {
            init3(t, m, lz, sz)
            return out("reinit_jump")
        }
        if (nu * nu / s > p.gateNis) {
            x3 = xp; p3 = pp
            skips += 1
            if (skips > p.maxSkips) {
                init3(t, m, lz, sz)
                return out("reinit_skips")
            }
            age += 1
            return out("gated")
        }
        val k = DoubleArray(3) { pp[it][0] / s }
        var xn = DoubleArray(3) { xp[it] + k[it] * nu }
        var pn = subOuter(pp, k, pp[0])
        var status = "update"
        if (zok) { // second measurement: ln Z = c - l
            val hz = doubleArrayOf(-1.0, 0.0, 1.0)
            val nz = lz!! - dot(hz, xn)
            val hp = vecMat(hz, pn)
            val sZ = dot(hp, hz) + sz!! * sz
            if (nz * nz / sZ <= p.gateNis) {
                val pHz = DoubleArray(3) { i -> dot(pn[i], hz) }
                val kz = DoubleArray(3) { pHz[it] / sZ }
                xn = DoubleArray(3) { xn[it] + kz[it] * nz }
                pn = subOuter(pn, kz, hp)
            } else {
                status = "update_zgated"
            }
        }
        x3 = xn; p3 = pn
        skips = 0
        age += 1
        return out(status)
    }

    override fun out(status: String): EkfOut {
        val xx = x3
        if (xx != null) {
            x = doubleArrayOf(xx[0], xx[1])
            val pp = p3!!
            pm = arrayOf(doubleArrayOf(pp[0][0], pp[0][1]), doubleArrayOf(pp[1][0], pp[1][1]))
        }
        return super.out(status)
    }
}

/** Output of [TrackDepth.step]: filtered depth z (NaN until a depth was seen) and the filter output. */
data class TrackDepthOut(val z: Double, val ekf: EkfOut)

/**
 * dtt.v12.ladder.TrackDepth (D5): HybridEKF [ln box scale, 1/TTC, c] (ln Z = c - ln scale) fed with the D4 depth. One instance per
 * track, frames in time order. [alphaDt] (frame period) is only used by the reference's r / alpha output of DepthEKF, not by HybridEKF.
 */
class TrackDepth(ekf: KfParams, private val kappa: Double, private val floor: Double, @Suppress("unused") private val alphaDt: Double = 0.1) {
    private val f = HybridEkf(ekf)

    fun step(t: Double, w: Double, h: Double, zHint: Double, zD4: Double, sigmaD4: Double, heightOnly: Boolean = true): TrackDepthOut {
        val lz = if (zD4.isFinite() && zD4 != 0.0 && zD4 > 0) ln(zD4) else null
        val o = f.step(t, w, h, zHint, heightOnly, lz, if (lz != null) measSigma(sigmaD4, kappa, floor) else null)
        val x = f.x3
        val z = if (x != null && f.p3!![2][2] < 25.0) Math.exp(x[2] - x[0]) else Double.NaN // c vague -> no depth yet
        return TrackDepthOut(z, o)
    }
}
