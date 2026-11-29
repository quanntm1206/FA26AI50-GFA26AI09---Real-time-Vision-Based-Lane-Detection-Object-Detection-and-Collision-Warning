package com.fa26ai71.adas.proto

import android.content.Context
import com.fa26ai71.adas.marking.LanePlausibility
import com.fa26ai71.adas.marking.VanishingPoint
import com.fa26ai71.adas.marking.VirtualLane
import com.fa26ai71.adas.marking.VpPoint
import org.json.JSONObject
import kotlin.math.roundToLong

/**
 * Setup (calibration) of the virtual lane (app_fps_protocol_v1 amendment 6, candidate CAL). Pure logic: the setup screen
 * ([CalibrationActivity]) feeds it the lanes of every camera frame; JVM unit tests feed it synthetic sequences.
 *
 * Steps, each one runs for a fixed time from its first frame ([start] begins the step, so the driver can first put the car where the
 * step asks):
 *  1. [Step.STRAIGHT] (>= [STRAIGHT_MS] = 10 s, driving straight in the middle of the lane): per frame the vanishing point (VP) of the ego
 *     pair (VanishingPoint.update: lines of the lower 40 % of both lanes, intersection accepted inside 0.30..0.60 H). Accepted when at
 *     least [MIN_VP_SAMPLES] = 50 VPs were accepted and the median absolute deviation of both x and y is below [MAX_VP_MAD_PX] = 15 px;
 *     the VP is then the median. Else [Failure.VP_FEW] / [Failure.VP_UNSTABLE].
 *  2. [Step.LEFT_ON_MARKING] ([MARKING_MS] = 3 s, left wheel on the left marking): median over the frames of the x at y = H of the left
 *     ego lane line (line of its lower 40 %, extrapolated down to the bottom row) = xLeft.
 *  3. [Step.RIGHT_ON_MARKING] (3 s, right wheel on the right marking): the same for the right ego lane = xRight.
 *  Then xLeft < xRight and 0.25 W <= xRight - xLeft <= 0.9 W ([validate]), else [Failure.ORDER] / [Failure.WIDTH]; the [Result] is the
 *  calibration. A marking step needs [MIN_SIDE_SAMPLES] frames with its lane ([Failure.NO_LEFT_LANE] / [Failure.NO_RIGHT_LANE]).
 *
 * The ego lanes are the ones of LanePlausibility.egoPair at y_ref = 0.85 H (nearest to the image centre per side). A step that failed
 * stays where it is until [retry]. All methods are synchronized (UI thread buttons, camera thread frames).
 */
class VirtualLaneCalibration(
    val imageW: Int,
    val imageH: Int,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    enum class Step { STRAIGHT, LEFT_ON_MARKING, RIGHT_ON_MARKING, DONE }

    enum class Failure { VP_FEW, VP_UNSTABLE, NO_LEFT_LANE, NO_RIGHT_LANE, ORDER, WIDTH }

    /** The stored / used calibration: VP and the x of both boundaries at the bottom row, for an [imageW] x [imageH] frame. */
    data class Result(
        val vpX: Float,
        val vpY: Float,
        val xLeft: Float,
        val xRight: Float,
        val imageW: Int,
        val imageH: Int,
        /** Epoch ms of the calibration (0 = not given in a hand-written vl_cal). */
        val created: Long = 0L,
    ) {
        init {
            require(imageW > 0 && imageH > 0) { "image ${imageW}x$imageH" }
            require(vpX.isFinite() && vpY.isFinite() && xLeft.isFinite() && xRight.isFinite()) { "calibration values must be finite" }
            require(vpY < imageH) { "vanishing row $vpY is not above the bottom row $imageH" }
            require(xLeft < xRight) { "x_left $xLeft must be left of x_right $xRight" }
        }

        val vp: VpPoint get() = VpPoint(vpX, vpY)

        /** {vp_x, vp_y, x_left, x_right, image_w, image_h, created}; pixel values rounded to 0.01. */
        fun toJson(): JSONObject = JSONObject().put("vp_x", r2(vpX)).put("vp_y", r2(vpY)).put("x_left", r2(xLeft)).put("x_right", r2(xRight))
            .put("image_w", imageW).put("image_h", imageH).put("created", created)

        /** The same calibration for a frame of [w] x [h] (pixel values scaled with the frame; this one when the size is the same). */
        fun scaledTo(w: Int, h: Int): Result {
            if (w == imageW && h == imageH) return this
            require(w > 0 && h > 0) { "image ${w}x$h" }
            val sx = w.toFloat() / imageW
            val sy = h.toFloat() / imageH
            return Result(vpX * sx, vpY * sy, xLeft * sx, xRight * sx, w, h, created)
        }

        /** VirtualLane.fromCalibration for a frame of [w] x [h]. */
        fun virtualLane(w: Int, h: Int): VirtualLane {
            val s = scaledTo(w, h)
            return VirtualLane.fromCalibration(s.vp, s.xLeft, s.xRight, w, h)
        }

        companion object {
            private fun r2(v: Float): Double = (v.toDouble() * 100.0).roundToLong() / 100.0

            /** Parses and validates the json of [toJson]; "created" is optional. Throws IllegalArgumentException for anything else. */
            fun fromJson(j: JSONObject): Result {
                fun num(k: String): Double {
                    require(j.has(k) && !j.isNull(k)) { "calibration json lacks $k" }
                    val v = j.optDouble(k, Double.NaN)
                    require(!v.isNaN()) { "calibration json $k is not a number" }
                    return v
                }
                val w = num("image_w")
                val h = num("image_h")
                require(w == Math.floor(w) && h == Math.floor(h)) { "image_w / image_h must be integers" }
                return Result(
                    num("vp_x").toFloat(), num("vp_y").toFloat(), num("x_left").toFloat(), num("x_right").toFloat(),
                    w.toInt(), h.toInt(), if (j.has("created") && !j.isNull("created")) j.optLong("created", 0L) else 0L,
                )
            }

            fun fromJson(text: String): Result = fromJson(
                try {
                    JSONObject(text)
                } catch (e: org.json.JSONException) {
                    throw IllegalArgumentException("calibration json: ${e.message}")
                },
            )
        }
    }

    /** State for the screen. [fraction] = share of the running step's time that has passed (0 when it is not running). */
    data class Progress(
        val step: Step,
        val running: Boolean,
        val failure: Failure?,
        val fraction: Float,
        /** STRAIGHT: accepted VPs so far; marking steps: frames with the lane so far. */
        val samples: Int,
        /** STRAIGHT: the live VP (median) once 5 VPs were accepted, null before; after STRAIGHT the accepted one. */
        val vp: VpPoint?,
        val result: Result?,
    )

    var step: Step = Step.STRAIGHT
        private set
    var running: Boolean = false
        private set
    var failure: Failure? = null
        private set
    var result: Result? = null
        private set

    private var stepStartMs: Long? = null
    private var vpEstimator = newVpEstimator()
    private var vpAccepted: VpPoint? = null
    private val sideSamples = ArrayList<Double>()
    private var xLeft: Double? = null
    private var xRight: Double? = null

    private fun newVpEstimator() = VanishingPoint(imageW, imageH, window = VP_WINDOW)

    /** Starts the current step (the first frame after this call is its time zero); no-op while running, after a failure or when done. */
    @Synchronized
    fun start() {
        if (running || failure != null || step == Step.DONE) return
        beginStep()
    }

    /**
     * After a failure: restarts the failed step ([Failure.ORDER] / [Failure.WIDTH]: both marking steps, as it is not known which was off);
     * while running: restarts the current step; when done: starts over with STRAIGHT. The restarted step runs at once.
     */
    @Synchronized
    fun retry() {
        when {
            step == Step.DONE -> restart()
            failure == Failure.ORDER || failure == Failure.WIDTH -> { step = Step.LEFT_ON_MARKING; xLeft = null; xRight = null }
        }
        failure = null
        beginStep()
    }

    /** Forgets everything and returns to STRAIGHT, stopped (the stored calibration is cleared by the caller, [VirtualLaneCalStore]). */
    @Synchronized
    fun restart() {
        step = Step.STRAIGHT
        running = false
        failure = null
        result = null
        stepStartMs = null
        vpEstimator = newVpEstimator()
        vpAccepted = null
        sideSamples.clear()
        xLeft = null
        xRight = null
    }

    private fun beginStep() {
        running = true
        stepStartMs = null
        sideSamples.clear()
        if (step == Step.STRAIGHT) {
            vpEstimator = newVpEstimator()
            vpAccepted = null
        }
    }

    /** One camera frame at [tMs] with the [lanes] (bitmap pixels) of the lane result in use. Ignored while no step runs. */
    @Synchronized
    fun onFrame(tMs: Long, lanes: List<List<Pair<Float, Float>>>): Progress {
        if (!running) return progress(tMs)
        val t0 = stepStartMs ?: tMs.also { stepStartMs = it }
        val (left, right) = LanePlausibility.egoPair(lanes, imageW.toFloat(), LanePlausibility.Y_REF_FRAC * imageH)
        when (step) {
            Step.STRAIGHT -> vpEstimator.update(left, right)
            Step.LEFT_ON_MARKING -> addBottomX(left)
            Step.RIGHT_ON_MARKING -> addBottomX(right)
            Step.DONE -> {}
        }
        if (tMs - t0 >= durationMs(step)) finishStep()
        return progress(tMs)
    }

    private fun addBottomX(lane: List<Pair<Float, Float>>?) {
        val x = lane?.let { VanishingPoint.lowerLine(it) }?.xAt(imageH.toDouble()) ?: return
        if (x.isFinite()) sideSamples.add(x)
    }

    private fun finishStep() {
        running = false
        when (step) {
            Step.STRAIGHT -> {
                val n = vpEstimator.count()
                val mad = vpEstimator.mad()
                when {
                    n < MIN_VP_SAMPLES -> failure = Failure.VP_FEW
                    mad == null || mad.x >= MAX_VP_MAD_PX || mad.y >= MAX_VP_MAD_PX -> failure = Failure.VP_UNSTABLE
                    else -> {
                        vpAccepted = vpEstimator.vp()
                        step = Step.LEFT_ON_MARKING
                    }
                }
            }
            Step.LEFT_ON_MARKING -> {
                if (sideSamples.size < MIN_SIDE_SAMPLES) failure = Failure.NO_LEFT_LANE
                else {
                    xLeft = VanishingPoint.median(sideSamples)
                    step = Step.RIGHT_ON_MARKING
                }
            }
            Step.RIGHT_ON_MARKING -> {
                if (sideSamples.size < MIN_SIDE_SAMPLES) failure = Failure.NO_RIGHT_LANE
                else {
                    xRight = VanishingPoint.median(sideSamples)
                    val xl = xLeft!!
                    val xr = xRight!!
                    val bad = validate(xl, xr, imageW)
                    val vp = vpAccepted!!
                    if (bad != null) failure = bad
                    else {
                        result = Result(vp.x, vp.y, xl.toFloat(), xr.toFloat(), imageW, imageH, clockMs())
                        step = Step.DONE
                    }
                }
            }
            Step.DONE -> {}
        }
    }

    @Synchronized
    fun progress(tMs: Long = stepStartMs ?: 0L): Progress {
        val t0 = stepStartMs
        val frac = if (!running || t0 == null) 0f else ((tMs - t0).toFloat() / durationMs(step)).coerceIn(0f, 1f)
        val samples = if (step == Step.STRAIGHT) vpEstimator.count() else sideSamples.size
        val vp = vpAccepted ?: vpEstimator.takeIf { step == Step.STRAIGHT && it.isEstablished() }?.vp()
        return Progress(step, running, failure, frac, samples, vp, result)
    }

    companion object {
        const val STRAIGHT_MS = 10_000L
        const val MARKING_MS = 3_000L
        /** STRAIGHT is accepted with at least this many accepted VPs ... */
        const val MIN_VP_SAMPLES = 50
        /** ... and a median absolute deviation of x and of y below this (px). */
        const val MAX_VP_MAD_PX = 15.0
        /** Frames with the lane a marking step needs (3 s). */
        const val MIN_SIDE_SAMPLES = 10
        /** xRight - xLeft must lie in [MIN_WIDTH_FRAC, MAX_WIDTH_FRAC] * W. */
        const val MIN_WIDTH_FRAC = 0.25
        const val MAX_WIDTH_FRAC = 0.9
        /** The VP estimator keeps every accepted VP of the 10 s step. */
        private const val VP_WINDOW = 100_000

        fun durationMs(step: Step): Long = if (step == Step.STRAIGHT) STRAIGHT_MS else MARKING_MS

        /** [Failure.ORDER] unless xLeft < xRight, [Failure.WIDTH] unless 0.25 W <= xRight - xLeft <= 0.9 W; null = valid. */
        fun validate(xLeft: Double, xRight: Double, imageW: Int): Failure? {
            if (!(xLeft < xRight)) return Failure.ORDER
            val w = xRight - xLeft
            if (w < MIN_WIDTH_FRAC * imageW || w > MAX_WIDTH_FRAC * imageW) return Failure.WIDTH
            return null
        }
    }
}

/** SharedPreferences "virtual_lane_cal" holds the calibration json of [VirtualLaneCalibration.Result.toJson] under the key "cal". */
object VirtualLaneCalStore {
    const val PREFS = "virtual_lane_cal"
    const val KEY = "cal"

    /** The stored calibration; null when none or when the stored text does not validate. */
    fun load(context: Context): VirtualLaneCalibration.Result? = runCatching {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, null)?.let { VirtualLaneCalibration.Result.fromJson(it) }
    }.getOrNull()

    fun save(context: Context, cal: VirtualLaneCalibration.Result) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, cal.toJson().toString()).apply()
    }

    /** Reset: removes the stored calibration. */
    fun clear(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(KEY).apply()
    }
}
