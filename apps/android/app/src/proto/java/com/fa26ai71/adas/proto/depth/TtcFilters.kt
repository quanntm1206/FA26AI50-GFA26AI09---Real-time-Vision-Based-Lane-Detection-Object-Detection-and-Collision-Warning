package com.fa26ai71.adas.proto.depth

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** One tracked object of a frame: box (px) and its V2-M distance (closing-speed gate, as the pipeline does). */
data class TtcInput(
    val trackId: Int, val cls: String, val x1: Double, val y1: Double, val x2: Double, val y2: Double, val zV2mM: Double,
) {
    val hPx: Double get() = max(y2 - y1, 1.0)
}

/** ttcS null = no TTC (not closing / too early); level 0 Safe, 1 Warning, 2 Critical; rate = 1/TTC estimate (EKF only). */
data class TtcResult(val ttcS: Double?, val level: Int, val rate: Double? = null)

/** Per-track TTC of one frame; [frame] = frame index at TtcParams.fps (t = frame / fps), as ADAS_Pipeline_v1 RangeTTC. */
interface TtcFilter {
    val name: String
    fun update(frame: Int, objects: List<TtcInput>): List<TtcResult>
    fun reset()
}

/** dtt.ttc.warning_level: NaN/null -> Safe. */
fun warningLevel(ttc: Double?, warnS: Double, criticalS: Double): Int = when {
    ttc == null || ttc.isNaN() -> 0
    ttc <= criticalS -> 2
    ttc <= warnS -> 1
    else -> 0
}

/**
 * LS-5: least-squares slope s of ln h over the last `window` consecutive frames of a track (dtt.ttc.ttc_from_scale),
 * TTC = max(1/s - (window-1)/(2 fps), 0) when s * Z_V2M > min_closing_mps, else none. State/pruning as RangeTTC (ls5).
 */
class TtcLs5(private val p: TtcParams) : TtcFilter {
    override val name = "ls5"
    private val hist = HashMap<Int, ArrayDeque<Pair<Int, Double>>>()

    override fun reset() = hist.clear()

    override fun update(frame: Int, objects: List<TtcInput>): List<TtcResult> {
        val w = p.window
        val dt = 1.0 / p.fps
        val out = objects.map { o ->
            val dq = hist.getOrPut(o.trackId) { ArrayDeque() }
            dq.addLast(frame to o.hPx)
            if (dq.size > w) dq.removeFirst()
            var ttc: Double? = null
            if (dq.size == w && dq.last().first - dq.first().first == w - 1) {
                val t = DoubleArray(w) { it * dt }
                val tm = t.average()
                val y = DoubleArray(w) { ln(dq[it].second) }
                val ym = y.average()
                var num = 0.0
                var den = 0.0
                for (i in 0 until w) {
                    num += (t[i] - tm) * (y[i] - ym)
                    den += (t[i] - tm) * (t[i] - tm)
                }
                val s = num / den
                if (s * o.zV2mM > p.minClosingMps) ttc = max(1.0 / s - (w - 1) * dt / 2, 0.0)
            }
            TtcResult(ttc, warningLevel(ttc, p.warnS, p.criticalS))
        }
        val alive = objects.map { it.trackId }.toSet()
        hist.entries.removeAll { (tid, dq) -> tid !in alive && dq.last().first < frame - w }
        return out
    }
}

/** dtt.ttc_kf.ScaleEKF: state [l = ln scale, r = 1/TTC], exact constant-closing-speed transition, NIS gate, re-init rules. */
class ScaleEkf(private val p: KfParams) {
    private var l = 0.0
    private var r = 0.0
    private var p00 = 0.0
    private var p01 = 0.0
    private var p10 = 0.0
    private var p11 = 0.0
    private var t = 0.0
    private var started = false
    private var skips = 0
    var age = 0
        private set

    val rate: Double get() = r
    val sigmaRate: Double get() = sqrt(max(p11, 0.0))

    private fun init(tNow: Double, m: Double) {
        l = m; r = 0.0
        p00 = p.sigmaL0 * p.sigmaL0; p01 = 0.0; p10 = 0.0; p11 = p.sigmaR0 * p.sigmaR0
        t = tNow; skips = 0; age = 1; started = true
    }

    /** Height-only measurement m = ln h (ekf_h), R = 2 sigma_e^2 / h^2. Returns the status of this frame. */
    fun step(tNow: Double, h: Double, zHint: Double): String {
        val se = p.sigmaE
        val m = ln(h)
        val rMeas = 2 * se * se / (h * h)
        if (!started || (tNow - t) > p.maxGapS) { init(tNow, m); return "init" }
        val T = tNow - t
        val rT = min(r * T, p.maxRT)
        val xp0 = l - ln(1 - rT)
        val xp1 = r / (1 - rT)
        val f01 = T / (1 - rT)
        val f11 = 1 / ((1 - rT) * (1 - rT))
        val sa = min(max(p.sigmaA / max(zHint, 1.0), p.saMin), p.saMax)
        val q00 = sa * sa * (T * T * T * T / 4)
        val q01 = sa * sa * (T * T * T / 2)
        val q11 = sa * sa * (T * T)
        // Pp = F P F^T + Q with F = [[1, f01], [0, f11]]
        val a00 = p00 + f01 * p10
        val a01 = p01 + f01 * p11
        val a10 = f11 * p10
        val a11 = f11 * p11
        val pp00 = a00 + a01 * f01 + q00
        val pp01 = a01 * f11 + q01
        val pp10 = a10 + a11 * f01 + q01
        val pp11 = a11 * f11 + q11
        t = tNow
        val nu = m - xp0
        val s = pp00 + rMeas
        if (kotlin.math.abs(nu) > ln(p.maxJump)) { init(tNow, m); return "reinit_jump" }
        if (nu * nu / s > p.gateNis) {
            l = xp0; r = xp1; p00 = pp00; p01 = pp01; p10 = pp10; p11 = pp11
            skips += 1
            if (skips > p.maxSkips) { init(tNow, m); return "reinit_skips" }
            age += 1
            return "gated"
        }
        val k0 = pp00 / s
        val k1 = pp10 / s
        l = xp0 + k0 * nu
        r = xp1 + k1 * nu
        // P = Pp - outer(K, Pp[0, :])
        p00 = pp00 - k0 * pp00; p01 = pp01 - k0 * pp01
        p10 = pp10 - k1 * pp00; p11 = pp11 - k1 * pp01
        skips = 0
        age += 1
        return "update"
    }
}

/** dtt.ttc_kf.Hysteresis: on/off thresholds on the rate + minimum hold time of a level. */
class TtcHysteresis(warnS: Double, criticalS: Double, warnOffS: Double, criticalOffS: Double, private val holdS: Double) {
    private val on1 = 1 / warnS
    private val off1 = 1 / warnOffS
    private val on2 = 1 / criticalS
    private val off2 = 1 / criticalOffS
    private var cur = 0
    private var since = -1e9

    fun step(x: Double?, t: Double): Int {
        val target0 = when {
            x == null || x.isNaN() -> 0
            cur == 2 -> if (x > off2) 2 else if (x > off1) 1 else 0
            cur == 1 -> if (x >= on2) 2 else if (x > off1) 1 else 0
            else -> if (x >= on2) 2 else if (x >= on1) 1 else 0
        }
        val target = if (target0 < cur && t - since < holdS) cur else target0
        if (target != cur) { cur = target; since = t }
        return cur
    }
}

/** EKF-h as ADAS_Pipeline_v1 RangeTTC._ttc_kf (filter ekf_h): ScaleEKF + Hysteresis per track, min_age, closing gate, pruning. */
class TtcEkfH(private val p: TtcParams) : TtcFilter {
    override val name = "ekf_h"
    private class State(val ekf: ScaleEkf, val hyst: TtcHysteresis, var lastFrame: Int)
    private val state = HashMap<Int, State>()
    // Python round() is round-half-even: round(0.25 * 10) = 2
    private val gapFrames = Math.rint(p.kf.maxGapS * p.fps).toInt() + 1

    override fun reset() = state.clear()

    override fun update(frame: Int, objects: List<TtcInput>): List<TtcResult> {
        val k = p.kf
        val out = objects.map { o ->
            val t = frame / p.fps
            val st = state.getOrPut(o.trackId) {
                State(ScaleEkf(k), TtcHysteresis(p.warnS, p.criticalS, k.warnOffS, k.criticalOffS, k.minHoldS), frame)
            }
            st.lastFrame = frame
            st.ekf.step(t, o.hPx, o.zV2mM)
            var r: Double? = if (st.ekf.age >= k.minAge) st.ekf.rate else null
            if (r != null && r * o.zV2mM <= p.minClosingMps) r = 0.0
            val ttc = if (r != null && r > 0 && 1.0 / r <= p.maxTtcS) 1.0 / r else null
            TtcResult(ttc, st.hyst.step(r, t), r)
        }
        val alive = objects.map { it.trackId }.toSet()
        state.entries.removeAll { (tid, s) -> tid !in alive && s.lastFrame < frame - gapFrames }
        return out
    }
}
