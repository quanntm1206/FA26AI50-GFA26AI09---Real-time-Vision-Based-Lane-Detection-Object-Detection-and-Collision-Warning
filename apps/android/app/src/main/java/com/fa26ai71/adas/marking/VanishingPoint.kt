package com.fa26ai71.adas.marking

import kotlin.math.abs

/** A point of the image plane, in the pixels of the lane coordinates (bitmap pixels). */
data class VpPoint(val x: Float, val y: Float)

/** A lane line x = a + b * y (y down, so b is the horizontal run per row). */
data class LaneLine(val a: Double, val b: Double) {
    fun xAt(y: Double): Double = a + b * y
}

/**
 * Vanishing point / horizon estimator (app_fps_protocol_v1 amendment 6, candidate VP): the ego lane boundaries are straight lines
 * on a flat road and converge to one point of the image, the vanishing point (Lee et al., VPGNet, ICCV 2017,
 * doi:10.1109/ICCV.2017.215); its row is the horizon row that the flat-road geometry of Stein, Mano, Shashua (IEEE IV 2003,
 * doi:10.1109/IVS.2003.1212895) uses with the camera height to turn image rows into distances.
 *
 * [update] takes the ego pair of one lane result (points (x, y) in bitmap pixels, in any order). Per lane it fits the line
 * x = a + b * y to the lower [LOWER_SHARE] (40 %) of the lane by y range (the points with y >= y_max - 0.4 * (y_max - y_min); at
 * least [MIN_POINTS] = 3 points, else the lane gives no line): the near part of a lane is the accurate one, and the far part is where
 * the row-anchor student bends onto neighbouring markings. The two lines meet in (x, y); the result is accepted when
 * [Y_MIN_FRAC] * H <= y <= [Y_MAX_FRAC] * H and 0 <= x <= W (parallel lines, a missing lane or a missing line are rejected). The state
 * is the running median of x and of y over the last [window] accepted results ([window] = 60 by default).
 *
 * [vp] = that median, or the fallback (W / 2, [fallbackHorizonFrac] * H) while fewer than [MIN_ACCEPTED] = 5 results are in the window.
 * [mad] = median absolute deviation of x and of y around the median (stability of the estimate; null below [MIN_ACCEPTED]).
 * [setFixed] = calibrated override: [vp] returns it and the running estimate is ignored (it keeps updating, so [clearFixed]
 * returns to the live estimate). [isEstablished] = a fixed point or [MIN_ACCEPTED] accepted results: below that [vp] is only the
 * fallback and a caller that filters with it (AdasPipeline, lane_vp=on) skips the filter instead.
 *
 * The lane thread calls [update], the pipeline thread reads [vp]: every method is synchronized. Mirrored in
 * scripts/phone/lane_mirror.py (VanishingPointMirror).
 */
class VanishingPoint(
    val imageW: Int,
    val imageH: Int,
    val fallbackHorizonFrac: Float = DEFAULT_FALLBACK_HORIZON_FRAC,
    val window: Int = DEFAULT_WINDOW,
) {
    init {
        require(imageW > 0 && imageH > 0) { "image ${imageW}x$imageH" }
        require(fallbackHorizonFrac in 0f..1f) { "fallbackHorizonFrac $fallbackHorizonFrac" }
        require(window >= 1) { "window $window" }
    }

    private val xs = ArrayDeque<Double>()
    private val ys = ArrayDeque<Double>()
    private var fixed: VpPoint? = null

    /** Intersection of the lower-40 % lines of [egoLeft] and [egoRight]; true when it was accepted into the window. */
    @Synchronized
    fun update(egoLeft: List<Pair<Float, Float>>?, egoRight: List<Pair<Float, Float>>?): Boolean {
        val l = egoLeft?.let { lowerLine(it) } ?: return false
        val r = egoRight?.let { lowerLine(it) } ?: return false
        val den = l.b - r.b
        if (abs(den) < MIN_SLOPE_DIFF) return false
        val y = (r.a - l.a) / den
        val x = l.a + l.b * y
        if (!x.isFinite() || !y.isFinite()) return false
        if (y < Y_MIN_FRAC * imageH || y > Y_MAX_FRAC * imageH || x < 0.0 || x > imageW) return false
        xs.addLast(x)
        ys.addLast(y)
        while (xs.size > window) {
            xs.removeFirst()
            ys.removeFirst()
        }
        return true
    }

    /** The calibrated point, else the median of the accepted results, else the fallback (W / 2, fallbackHorizonFrac * H). */
    @Synchronized
    fun vp(): VpPoint {
        fixed?.let { return it }
        if (xs.size < MIN_ACCEPTED) return VpPoint(imageW / 2f, fallbackHorizonFrac * imageH)
        return VpPoint(median(xs.toList()).toFloat(), median(ys.toList()).toFloat())
    }

    /** Median absolute deviation of x and y of the accepted results; null while fewer than [MIN_ACCEPTED] are in the window. */
    @Synchronized
    fun mad(): VpPoint? {
        if (xs.size < MIN_ACCEPTED) return null
        val mx = median(xs.toList())
        val my = median(ys.toList())
        return VpPoint(median(xs.map { abs(it - mx) }).toFloat(), median(ys.map { abs(it - my) }).toFloat())
    }

    /** Number of accepted results in the window (at most [window]). */
    @Synchronized
    fun count(): Int = xs.size

    /** A fixed point or at least [MIN_ACCEPTED] accepted results: [vp] is a measurement, not the fallback. */
    @Synchronized
    fun isEstablished(): Boolean = fixed != null || xs.size >= MIN_ACCEPTED

    /** Calibrated override (the lane / camera calibration knows the horizon): [vp] returns (x, y) until [clearFixed]. */
    @Synchronized
    fun setFixed(x: Float, y: Float) {
        fixed = VpPoint(x, y)
    }

    @Synchronized
    fun clearFixed() {
        fixed = null
    }

    /** Forget the accepted results (the fixed point stays). */
    @Synchronized
    fun reset() {
        xs.clear()
        ys.clear()
    }

    companion object {
        const val DEFAULT_FALLBACK_HORIZON_FRAC = 0.45f
        const val DEFAULT_WINDOW = 60
        /** Accepted results needed before the median replaces the fallback. */
        const val MIN_ACCEPTED = 5
        /** Share of the lane (by y range, from its near end) the line is fitted on. */
        const val LOWER_SHARE = 0.4
        /** Fewest points of the line fit. */
        const val MIN_POINTS = 3
        /** The VP row must lie in [Y_MIN_FRAC * H, Y_MAX_FRAC * H]. */
        const val Y_MIN_FRAC = 0.30
        const val Y_MAX_FRAC = 0.60
        /** Lines whose slopes differ by less than this are parallel. */
        const val MIN_SLOPE_DIFF = 1e-9

        /**
         * Least-squares line x = a + b * y through the lower [LOWER_SHARE] of [pts] by y range; null with fewer than [MIN_POINTS] points
         * in total or in that part, or when they all share one y.
         */
        fun lowerLine(pts: List<Pair<Float, Float>>): LaneLine? {
            if (pts.size < MIN_POINTS) return null
            var yMax = Double.NEGATIVE_INFINITY
            var yMin = Double.POSITIVE_INFINITY
            for (p in pts) {
                val y = p.second.toDouble()
                if (y > yMax) yMax = y
                if (y < yMin) yMin = y
            }
            val thr = yMax - LOWER_SHARE * (yMax - yMin)
            val low = pts.filter { it.second.toDouble() >= thr }
            if (low.size < MIN_POINTS) return null
            val n = low.size
            val ym = low.sumOf { it.second.toDouble() } / n
            val xm = low.sumOf { it.first.toDouble() } / n
            var syy = 0.0
            var sxy = 0.0
            for (p in low) {
                val dy = p.second.toDouble() - ym
                syy += dy * dy
                sxy += dy * (p.first.toDouble() - xm)
            }
            if (syy < 1e-9) return null
            val b = sxy / syy
            return LaneLine(xm - b * ym, b)
        }

        /** Median; the mean of the two middle values for an even count. */
        fun median(values: List<Double>): Double {
            val s = values.sorted()
            val n = s.size
            return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2.0
        }
    }
}
