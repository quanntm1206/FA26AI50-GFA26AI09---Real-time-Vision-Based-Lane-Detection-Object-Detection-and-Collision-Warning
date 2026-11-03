package com.fa26ai71.adas.teach

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/**
 * "Teach" lane-crossing calibration (no intrinsics, no tape measure): with the phone fixed in its mount, the image column
 * of a lane line at a few rows just in front of the bonnet is a monotonic function of where that line is relative to the
 * wheels. The driver parks (stationary) with the left wheel touching a painted line, then centred, then with the right
 * wheel touching; the app stores the line columns at the reference rows. While driving, a line reaching the taught
 * "touch" column means the wheel is on the line.
 *
 * All coordinates are analysis-image pixels (upright, rotation 0).
 */
data class Pt(val x: Double, val y: Double)

object LaneMath {
    /** Column of a polyline at row [y] (linear interpolation; small extrapolation up to [extrapolatePx]). */
    fun xAtRow(points: List<Pt>, y: Double, extrapolatePx: Double = 12.0): Double? {
        if (points.size < 2) return null
        val sorted = points.sortedBy { it.y }
        val first = sorted.first()
        val last = sorted.last()
        if (y < first.y - extrapolatePx || y > last.y + extrapolatePx) return null
        val (a, b) = when {
            y <= first.y -> sorted[0] to sorted[1]
            y >= last.y -> sorted[sorted.size - 2] to sorted[sorted.size - 1]
            else -> {
                val i = sorted.indexOfFirst { it.y >= y }
                sorted[i - 1] to sorted[i]
            }
        }
        if (abs(b.y - a.y) < 1e-6) return (a.x + b.x) / 2
        return a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y)
    }

    fun median(values: List<Double>): Double? {
        if (values.isEmpty()) return null
        val s = values.sorted()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2
    }

    fun mad(values: List<Double>): Double? {
        val m = median(values) ?: return null
        return median(values.map { abs(it - m) })
    }
}

/** Processing window inside the analysis frame (the lane model sees only this crop). */
data class CropSpec(val width: Int, val height: Int, val topFraction: Double) {
    val cropHeight: Int get() = minOf(height, (width / CULANE_ASPECT).toInt())
    val top: Int get() = (topFraction * height).toInt().coerceIn(0, height - cropHeight)
    val bottom: Int get() = top + cropHeight

    /** Reference rows (analysis pixels) in the near field of the crop. */
    fun referenceRows(): List<Double> = REF_FRACTIONS.map { top + it * cropHeight }

    companion object {
        const val CULANE_ASPECT = 1640.0 / 590.0
        val REF_FRACTIONS = listOf(0.80, 0.85, 0.90, 0.95)
    }
}

enum class TeachPose { LEFT_TOUCH, CENTER, RIGHT_TOUCH }

/** Columns of the ego boundary candidates at each reference row for one frame (null = not observed). */
data class EgoColumns(val left: List<Double?>, val right: List<Double?>)

object EgoSelector {
    /** Left candidate = rightmost line left of the image centre; right candidate = leftmost line right of it (per row). */
    fun select(lines: List<List<Pt>>, rows: List<Double>, imageWidth: Int): EgoColumns {
        val cx = imageWidth / 2.0
        val left = rows.map { y -> lines.mapNotNull { LaneMath.xAtRow(it, y) }.filter { it < cx }.maxOrNull() }
        val right = rows.map { y -> lines.mapNotNull { LaneMath.xAtRow(it, y) }.filter { it >= cx }.minOrNull() }
        return EgoColumns(left, right)
    }
}

data class TeachResult(val ok: Boolean, val columns: List<Double?>, val frames: Int, val spreadPx: Double?, val reason: String?)

/** Accumulates frames while the car is stationary in one teach pose. */
class TeachAccumulator(private val pose: TeachPose, private val rows: List<Double>) {
    private val leftSamples = rows.map { mutableListOf<Double>() }
    private val rightSamples = rows.map { mutableListOf<Double>() }
    var frames = 0
        private set

    fun add(ego: EgoColumns) {
        frames += 1
        ego.left.forEachIndexed { i, v -> if (v != null) leftSamples[i] += v }
        ego.right.forEachIndexed { i, v -> if (v != null) rightSamples[i] += v }
    }

    /** For LEFT_TOUCH only the left line matters, for RIGHT_TOUCH the right one; CENTER returns left+right (2*rows). */
    fun finish(minFrames: Int = 8, maxSpreadPx: Double = 10.0): TeachResult {
        val sides = when (pose) {
            TeachPose.LEFT_TOUCH -> listOf(leftSamples)
            TeachPose.RIGHT_TOUCH -> listOf(rightSamples)
            TeachPose.CENTER -> listOf(leftSamples, rightSamples)
        }
        val columns = mutableListOf<Double?>()
        var worstSpread = 0.0
        var observedRows = 0
        for (side in sides) {
            for (samples in side) {
                if (samples.size >= minFrames) {
                    val spread = LaneMath.mad(samples)!! * 1.4826
                    worstSpread = maxOf(worstSpread, spread)
                    columns += LaneMath.median(samples)
                    observedRows += 1
                } else {
                    columns += null
                }
            }
        }
        val needed = sides.size * 2                                      // at least 2 reference rows per side
        return when {
            frames < minFrames -> TeachResult(false, columns, frames, null, "QUÁ ÍT FRAME ($frames)")
            observedRows < needed -> TeachResult(false, columns, frames, null, "KHÔNG THẤY VẠCH ĐỦ RÕ")
            worstSpread > maxSpreadPx -> TeachResult(false, columns, frames, worstSpread, "VẠCH DAO ĐỘNG ${"%.1f".format(worstSpread)} px (xe có đứng yên?)")
            else -> TeachResult(true, columns, frames, worstSpread, null)
        }
    }
}

/** Taught reference columns per reference row. */
data class TeachProfile(
    val imageWidth: Int,
    val imageHeight: Int,
    val cropTopFraction: Double,
    val rows: List<Double>,
    val leftTouch: List<Double?>,
    val leftCenter: List<Double?>,
    val rightCenter: List<Double?>,
    val rightTouch: List<Double?>,
    val pitchDeg: Double?,
    val rollDeg: Double?,
    val createdUtc: String,
) {
    fun complete(): Boolean = usableRows().size >= 2

    /** Rows where all four columns exist and are physically ordered: the left line moves RIGHT in the image when the car
     *  drifts left, so leftCenter < leftTouch < rightTouch < rightCenter. */
    fun usableRows(): List<Int> = rows.indices.filter { i ->
        val lt = leftTouch.getOrNull(i); val lc = leftCenter.getOrNull(i); val rc = rightCenter.getOrNull(i); val rt = rightTouch.getOrNull(i)
        lt != null && lc != null && rc != null && rt != null && lc < lt && lt < rt && rt < rc
    }

    fun matches(width: Int, height: Int, cropTop: Double): Boolean =
        width == imageWidth && height == imageHeight && abs(cropTop - cropTopFraction) < 1e-6

    fun toJson(): String = JSONObject()
        .put("schema", "laneteach-profile-v1")
        .put("image_width", imageWidth).put("image_height", imageHeight).put("crop_top_fraction", cropTopFraction)
        .put("rows", JSONArray(rows)).put("left_touch", arr(leftTouch)).put("left_center", arr(leftCenter))
        .put("right_center", arr(rightCenter)).put("right_touch", arr(rightTouch))
        .put("pitch_deg", pitchDeg ?: JSONObject.NULL).put("roll_deg", rollDeg ?: JSONObject.NULL)
        .put("created_utc", createdUtc).toString(2)

    companion object {
        private fun arr(v: List<Double?>) = JSONArray(v.map { it ?: JSONObject.NULL })
        private fun list(a: JSONArray) = (0 until a.length()).map { if (a.isNull(it)) null else a.getDouble(it) }

        fun fromJson(text: String): TeachProfile {
            val o = JSONObject(text)
            require(o.getString("schema") == "laneteach-profile-v1")
            return TeachProfile(
                o.getInt("image_width"), o.getInt("image_height"), o.getDouble("crop_top_fraction"),
                list(o.getJSONArray("rows")).map { it!! }, list(o.getJSONArray("left_touch")), list(o.getJSONArray("left_center")),
                list(o.getJSONArray("right_center")), list(o.getJSONArray("right_touch")),
                if (o.isNull("pitch_deg")) null else o.getDouble("pitch_deg"), if (o.isNull("roll_deg")) null else o.getDouble("roll_deg"),
                o.getString("created_utc"),
            )
        }
    }
}

enum class LaneState { UNTAUGHT, NO_LANE, OK, APPROACH_LEFT, APPROACH_RIGHT, CROSS_LEFT, CROSS_RIGHT, SUSPENDED_TILT }

data class FrameAssessment(
    val state: LaneState,
    val leftProgress: Double?,      // 0 = centred position of the left line, 1 = left wheel on the line
    val rightProgress: Double?,
    val reason: String? = null,
)

/**
 * Per-frame assessment + temporal hysteresis. A line between the two taught touch columns is under the car: it is
 * reported on the side it came from (last approach/cross side), else on the nearer touch column.
 */
class CrossingDetector(
    private val profile: TeachProfile,
    private val approachAt: Double = 0.6,
    private val raiseFrames: Int = 2,
    private val clearFrames: Int = 3,
    private val maxPitchDeltaDeg: Double = 2.0,
    private val maxRollDeltaDeg: Double = 3.0,
) {
    private val rowsIdx = profile.usableRows()
    private var lastSide: LaneState? = null
    private var candidate: LaneState = LaneState.OK
    private var candidateCount = 0
    var current: LaneState = LaneState.OK
        private set

    fun instantaneous(lines: List<List<Pt>>, pitchDeg: Double?, rollDeg: Double?): FrameAssessment {
        if (rowsIdx.size < 2) return FrameAssessment(LaneState.UNTAUGHT, null, null)
        if (pitchDeg != null && rollDeg != null && profile.pitchDeg != null && profile.rollDeg != null) {
            val dp = abs(pitchDeg - profile.pitchDeg); val dr = abs(rollDeg - profile.rollDeg)
            if (dp > maxPitchDeltaDeg || dr > maxRollDeltaDeg) {
                return FrameAssessment(LaneState.SUSPENDED_TILT, null, null, "nghiêng ${"%.1f".format(dp)}°/${"%.1f".format(dr)}°")
            }
        }
        val leftP = mutableListOf<Double>(); val rightP = mutableListOf<Double>(); val under = mutableListOf<Double>()
        for (i in rowsIdx) {
            val y = profile.rows[i]
            val lt = profile.leftTouch[i]!!; val lc = profile.leftCenter[i]!!; val rc = profile.rightCenter[i]!!; val rt = profile.rightTouch[i]!!
            val xs = lines.mapNotNull { LaneMath.xAtRow(it, y) }
            // left boundary region: columns left of the left touch column; right region: right of the right touch column
            xs.filter { it < lt }.maxOrNull()?.let { leftP += (it - lc) / (lt - lc) }
            xs.filter { it > rt }.minOrNull()?.let { rightP += (rc - it) / (rc - rt) }
            // a line between the touch columns is under the car (straddled): signed position -1 (left wheel) .. +1 (right wheel)
            xs.filter { it in lt..rt }.forEach { under += 2 * (it - lt) / (rt - lt) - 1 }
        }
        val lp = LaneMath.median(leftP); val rp = LaneMath.median(rightP)
        if (lp == null && rp == null && under.isEmpty()) return FrameAssessment(LaneState.NO_LANE, null, null)
        val state = when {
            under.size >= 2 -> {
                val pos = LaneMath.median(under)!!
                when (lastSide) {
                    LaneState.APPROACH_LEFT, LaneState.CROSS_LEFT -> LaneState.CROSS_LEFT
                    LaneState.APPROACH_RIGHT, LaneState.CROSS_RIGHT -> LaneState.CROSS_RIGHT
                    else -> if (pos <= 0) LaneState.CROSS_LEFT else LaneState.CROSS_RIGHT
                }
            }
            lp != null && lp >= 1.0 -> LaneState.CROSS_LEFT
            rp != null && rp >= 1.0 -> LaneState.CROSS_RIGHT
            lp != null && lp >= approachAt && (rp == null || lp - approachAt >= rp - approachAt) -> LaneState.APPROACH_LEFT
            rp != null && rp >= approachAt -> LaneState.APPROACH_RIGHT
            else -> LaneState.OK
        }
        return FrameAssessment(state, lp, rp)
    }

    /** Hysteresis: a new non-OK state needs [raiseFrames] consecutive frames; returning to OK needs [clearFrames]. */
    fun update(lines: List<List<Pt>>, pitchDeg: Double?, rollDeg: Double?): FrameAssessment {
        val a = instantaneous(lines, pitchDeg, rollDeg)
        if (a.state == LaneState.SUSPENDED_TILT || a.state == LaneState.UNTAUGHT) {
            candidate = a.state; candidateCount = 0; current = a.state
            return a
        }
        if (a.state == candidate) candidateCount += 1 else { candidate = a.state; candidateCount = 1 }
        val needed = if (a.state == LaneState.OK || a.state == LaneState.NO_LANE) clearFrames else raiseFrames
        if (candidateCount >= needed) current = a.state
        if (current in setOf(LaneState.APPROACH_LEFT, LaneState.CROSS_LEFT, LaneState.APPROACH_RIGHT, LaneState.CROSS_RIGHT)) lastSide = current
        if (current == LaneState.OK && candidateCount >= 5 * clearFrames) lastSide = null
        return a.copy(state = current)
    }
}
