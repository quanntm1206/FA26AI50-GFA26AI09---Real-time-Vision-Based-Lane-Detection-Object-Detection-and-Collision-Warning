package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.MarkDecision
import com.fa26ai71.adas.marking.MarkingCore
import com.fa26ai71.adas.marking.Polyline
import com.fa26ai71.adas.teach.Pt
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * crossing_v1 (protocol `lane_events_protocol_v1` / components_fixed.crossing_v1).
 * Ground projection ports `adas_baselines.lane.intrusion.project_image_points_to_ground`.
 *
 * Schema tip for JSONL / bench (`lane_events_frame_v1`): margins, raw/held state, fits,
 * marking L/R (frame+voted), events emitted this frame, timings.
 */
data class CameraProfile(
    val cameraId: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    val distortionCoefficients: DoubleArray,
    val cameraHeightM: Double,
    val cameraPitchDeg: Double,
    val cameraYawDeg: Double,
    val cameraRollDeg: Double,
    val cameraOffsetFromVehicleCenterM: Double,
    val calibrationMethod: String,
    val calibrationError: Double,
) {
    fun scaledToFrame(frameW: Int, frameH: Int): CameraProfile {
        val sx = frameW.toDouble() / imageWidth.toDouble()
        val sy = frameH.toDouble() / imageHeight.toDouble()
        return copy(
            imageWidth = frameW,
            imageHeight = frameH,
            fx = fx * sx,
            fy = fy * sy,
            cx = cx * sx,
            cy = cy * sy,
        )
    }
}

data class BoundaryFit(val yAt5m: Double, val slope: Double, val nPoints: Int)

data class LaneEvent(
    val kind: String,
    val tNs: Long,
    val side: String,
    val severity: String,
)

data class FrameLaneEvents(
    val marginLeftM: Double?,
    val marginRightM: Double?,
    val rawState: String,
    val heldState: String,
    val leftFit: BoundaryFit?,
    val rightFit: BoundaryFit?,
    val events: List<LaneEvent>,
    val egoLeftIdx: Int?,
    val egoRightIdx: Int?,
    val ms: Double,
)

object LaneEventsGeom {
    const val VEHICLE_WIDTH_M = 1.80
    const val HALF_WIDTH_M = 0.90
    const val FIT_X_MIN_M = 4.0
    const val FIT_X_MAX_M = 15.0
    const val EVAL_X_M = 5.0
    const val NEAR_M = 0.30
    const val HOLD_S = 0.3
    const val LANE_CHANGE_PERSIST_S = 0.5
    const val TRACK_GATE_M = 1.0
    const val BANNER_S = 1.5

    class GroundProjectError(msg: String) : IllegalArgumentException(msg)

    /** Port of `_rotation_matrix` (roll→pitch→yaw, camera x-right/y-down/z-forward). */
    fun rotationMatrix(profile: CameraProfile): Array<DoubleArray> {
        val roll = Math.toRadians(profile.cameraRollDeg)
        val pitch = Math.toRadians(profile.cameraPitchDeg)
        val yaw = Math.toRadians(profile.cameraYawDeg)
        val cr = cos(roll); val sr = sin(roll)
        val cp = cos(pitch); val sp = sin(pitch)
        val cy = cos(yaw); val sy = sin(yaw)
        return arrayOf(
            doubleArrayOf(cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            doubleArrayOf(sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            doubleArrayOf(-sp, cp * sr, cp * cr),
        )
    }

    private fun matvec(m: Array<DoubleArray>, v: DoubleArray): DoubleArray =
        DoubleArray(3) { i -> m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] }

    /**
     * Project undistorted pixels to z=0 in vehicle coordinates (x-forward, y-left, z-up).
     * Raises [GroundProjectError] when a ray misses the ground in front of the camera.
     */
    fun projectImagePointsToGround(
        imagePointsPx: List<Pair<Double, Double>>,
        profile: CameraProfile,
    ): List<Triple<Double, Double, Double>> {
        val rotation = rotationMatrix(profile)
        val origin = doubleArrayOf(profile.cameraOffsetFromVehicleCenterM, 0.0, profile.cameraHeightM)
        return imagePointsPx.mapIndexed { index, (u, v) ->
            require(u.isFinite() && v.isFinite()) { "image point $index must be finite" }
            val cameraRay = doubleArrayOf((u - profile.cx) / profile.fx, (v - profile.cy) / profile.fy, 1.0)
            val baseVehicleRay = doubleArrayOf(cameraRay[2], -cameraRay[0], -cameraRay[1])
            val d = matvec(rotation, baseVehicleRay)
            val dz = d[2]
            if (dz >= -1e-9) {
                throw GroundProjectError("image point $index ray does not intersect the ground plane")
            }
            val scale = -origin[2] / dz
            if (scale <= 0) {
                throw GroundProjectError("image point $index ray does not intersect the ground plane in front of camera")
            }
            Triple(origin[0] + scale * d[0], origin[1] + scale * d[1], 0.0)
        }
    }

    /** Soft project: skip pixels whose rays miss the ground (bench / live polylines near horizon). */
    fun projectSoft(
        imagePointsPx: List<Pair<Double, Double>>,
        profile: CameraProfile,
    ): List<Pair<Double, Double>> {
        val out = ArrayList<Pair<Double, Double>>(imagePointsPx.size)
        for (p in imagePointsPx) {
            try {
                val g = projectImagePointsToGround(listOf(p), profile).single()
                out += g.first to g.second
            } catch (_: GroundProjectError) {
                // skip
            }
        }
        return out
    }

    fun fitBoundary(groundXy: List<Pair<Double, Double>>): BoundaryFit? {
        val xs = ArrayList<Double>()
        val ys = ArrayList<Double>()
        for ((x, y) in groundXy) {
            if (x in FIT_X_MIN_M..FIT_X_MAX_M && x.isFinite() && y.isFinite()) {
                xs += x
                ys += y
            }
        }
        if (xs.size < 3) return null
        val n = xs.size.toDouble()
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        for (i in xs.indices) {
            sx += xs[i]; sy += ys[i]
            sxx += xs[i] * xs[i]
            sxy += xs[i] * ys[i]
        }
        val den = n * sxx - sx * sx
        if (abs(den) < 1e-12) return null
        val b = (n * sxy - sx * sy) / den
        val a = (sy - b * sx) / n
        val y5 = a + b * EVAL_X_M
        return BoundaryFit(yAt5m = y5, slope = b, nPoints = xs.size)
    }

    fun severity(voted: MarkDecision?): String {
        val t = voted?.type
        val m = voted?.multiplicity
        if (t == null) return "CROSSING_UNKNOWN_MARKING"
        if (t == "solid" || m == "double") return "VIOLATION_SOLID"
        if (t == "broken") return "LANE_CHANGE"
        return "CROSSING_UNKNOWN_MARKING"
    }

    fun markingLabel(voted: MarkDecision?): String {
        if (voted?.type == null) return "unknown"
        val mult = if (voted.multiplicity == "double") "double_" else ""
        val color = voted.color ?: "white"
        return "${mult}${voted.type}_$color"
    }

    fun rawState(marginLeft: Double?, marginRight: Double?): String {
        data class Cand(val state: String, val rank: Int, val margin: Double)
        val cands = ArrayList<Cand>()
        if (marginLeft != null) {
            when {
                marginLeft < 0.0 -> cands += Cand("CROSSING_LEFT", 2, marginLeft)
                marginLeft < NEAR_M -> cands += Cand("NEAR_LEFT", 1, marginLeft)
            }
        }
        if (marginRight != null) {
            when {
                marginRight < 0.0 -> cands += Cand("CROSSING_RIGHT", 2, marginRight)
                marginRight < NEAR_M -> cands += Cand("NEAR_RIGHT", 1, marginRight)
            }
        }
        if (cands.isEmpty()) return "CENTERED"
        return cands.maxWith(compareBy({ it.rank }, { -it.margin })).state
    }
}

/**
 * Stateful crossing / lane-change engine. One instance per live session or bench run.
 */
class LaneEventEngine(private var profile: CameraProfile) {
    private var heldState: String = "CENTERED"
    private var pendingState: String = "CENTERED"
    private var pendingSinceNs: Long? = null

    private var trackLeftY: Double? = null
    private var trackRightY: Double? = null
    private var prevLeftY: Double? = null
    private var prevRightY: Double? = null

    private var leftSignChangeNs: Long? = null
    private var leftSignChangeFirstNs: Long? = null
    private var leftTargetSign: Int = 0
    private var leftEmitted: Boolean = false

    private var rightSignChangeNs: Long? = null
    private var rightSignChangeFirstNs: Long? = null
    private var rightTargetSign: Int = 0
    private var rightEmitted: Boolean = false

    fun setProfile(p: CameraProfile) {
        profile = p
    }

    fun reset() {
        heldState = "CENTERED"
        pendingState = "CENTERED"
        pendingSinceNs = null
        trackLeftY = null
        trackRightY = null
        prevLeftY = null
        prevRightY = null
        leftSignChangeNs = null
        leftSignChangeFirstNs = null
        leftTargetSign = 0
        leftEmitted = false
        rightSignChangeNs = null
        rightSignChangeFirstNs = null
        rightTargetSign = 0
        rightEmitted = false
    }

    fun update(
        tNs: Long,
        lanes: List<List<Pt>>,
        imageW: Int,
        imageH: Int,
        markingLeft: MarkDecision?,
        markingRight: MarkDecision?,
        egoLeftIdx: Int? = null,
        egoRightIdx: Int? = null,
    ): FrameLaneEvents {
        val t0 = System.nanoTime()
        val polys = lanes.filter { it.size >= 2 }.map { l ->
            Polyline(DoubleArray(l.size) { l[it].x }, DoubleArray(l.size) { l[it].y })
        }
        val geo = if (egoLeftIdx != null && egoRightIdx != null) {
            null
        } else {
            MarkingCore.egoGeometry(polys, imageW, imageH)
        }
        val leftIdx = egoLeftIdx ?: geo?.left
        val rightIdx = egoRightIdx ?: geo?.right

        val leftFit = leftIdx?.let { idx ->
            if (idx !in lanes.indices) null
            else fitLane(lanes[idx])
        }
        val rightFit = rightIdx?.let { idx ->
            if (idx !in lanes.indices) null
            else fitLane(lanes[idx])
        }

        val marginLeft = leftFit?.let { it.yAt5m - LaneEventsGeom.HALF_WIDTH_M }
        val marginRight = rightFit?.let { -it.yAt5m - LaneEventsGeom.HALF_WIDTH_M }
        val raw = LaneEventsGeom.rawState(marginLeft, marginRight)
        val held = updateHold(tNs, raw)

        val events = ArrayList<LaneEvent>()
        events += updateLaneChange(
            tNs = tNs,
            side = "left",
            fit = leftFit,
            trackY = { trackLeftY },
            setTrack = { trackLeftY = it },
            prevY = { prevLeftY },
            setPrev = { prevLeftY = it },
            marking = markingLeft,
            getSignChangeNs = { leftSignChangeNs },
            setSignChangeNs = { leftSignChangeNs = it },
            getFirstNs = { leftSignChangeFirstNs },
            setFirstNs = { leftSignChangeFirstNs = it },
            getTarget = { leftTargetSign },
            setTarget = { leftTargetSign = it },
            getEmitted = { leftEmitted },
            setEmitted = { leftEmitted = it },
            expectFromPositive = true,
        )
        events += updateLaneChange(
            tNs = tNs,
            side = "right",
            fit = rightFit,
            trackY = { trackRightY },
            setTrack = { trackRightY = it },
            prevY = { prevRightY },
            setPrev = { prevRightY = it },
            marking = markingRight,
            getSignChangeNs = { rightSignChangeNs },
            setSignChangeNs = { rightSignChangeNs = it },
            getFirstNs = { rightSignChangeFirstNs },
            setFirstNs = { rightSignChangeFirstNs = it },
            getTarget = { rightTargetSign },
            setTarget = { rightTargetSign = it },
            getEmitted = { rightEmitted },
            setEmitted = { rightEmitted = it },
            expectFromPositive = false,
        )

        return FrameLaneEvents(
            marginLeftM = marginLeft,
            marginRightM = marginRight,
            rawState = raw,
            heldState = held,
            leftFit = leftFit,
            rightFit = rightFit,
            events = events,
            egoLeftIdx = leftIdx,
            egoRightIdx = rightIdx,
            ms = (System.nanoTime() - t0) / 1e6,
        )
    }

    private fun fitLane(lane: List<Pt>): BoundaryFit? {
        val pts = lane.map { it.x to it.y }
        val ground = LaneEventsGeom.projectSoft(pts, profile)
        return LaneEventsGeom.fitBoundary(ground)
    }

    private fun updateHold(tNs: Long, raw: String): String {
        if (raw == pendingState) {
            val since = pendingSinceNs
            if (since != null && (tNs - since) / 1e9 >= LaneEventsGeom.HOLD_S) {
                heldState = raw
            }
        } else {
            pendingState = raw
            pendingSinceNs = tNs
        }
        return heldState
    }

    private fun updateLaneChange(
        tNs: Long,
        side: String,
        fit: BoundaryFit?,
        trackY: () -> Double?,
        setTrack: (Double?) -> Unit,
        prevY: () -> Double?,
        setPrev: (Double?) -> Unit,
        marking: MarkDecision?,
        getSignChangeNs: () -> Long?,
        setSignChangeNs: (Long?) -> Unit,
        getFirstNs: () -> Long?,
        setFirstNs: (Long?) -> Unit,
        getTarget: () -> Int,
        setTarget: (Int) -> Unit,
        getEmitted: () -> Boolean,
        setEmitted: (Boolean) -> Unit,
        expectFromPositive: Boolean,
    ): List<LaneEvent> {
        if (fit == null) return emptyList()
        val y = fit.yAt5m
        val prevTrack = trackY()
        if (prevTrack == null || abs(y - prevTrack) <= LaneEventsGeom.TRACK_GATE_M) {
            setTrack(y)
        } else {
            // New boundary identity — reset sign-change bookkeeping for this side.
            setTrack(y)
            setPrev(null)
            setSignChangeNs(null)
            setFirstNs(null)
            setTarget(0)
            setEmitted(false)
            setPrev(y)
            return emptyList()
        }

        val prev = prevY()
        setPrev(y)
        if (prev == null) return emptyList()

        val prevSign = sign(prev)
        val curSign = sign(y)
        val events = ArrayList<LaneEvent>()

        if (prevSign != 0 && curSign != 0 && prevSign != curSign) {
            val okDirection = if (expectFromPositive) prevSign > 0 && curSign < 0 else prevSign < 0 && curSign > 0
            if (okDirection) {
                setSignChangeNs(tNs)
                setFirstNs(tNs)
                setTarget(curSign)
                setEmitted(false)
            } else {
                setSignChangeNs(null)
                setFirstNs(null)
                setTarget(0)
                setEmitted(false)
            }
        }

        val changeNs = getSignChangeNs()
        val firstNs = getFirstNs()
        if (changeNs != null && firstNs != null && !getEmitted()) {
            if (curSign == getTarget() && curSign != 0) {
                if ((tNs - changeNs) / 1e9 >= LaneEventsGeom.LANE_CHANGE_PERSIST_S) {
                    val sev = LaneEventsGeom.severity(marking)
                    val kind = when (sev) {
                        "VIOLATION_SOLID" -> "VIOLATION_SOLID"
                        "CROSSING_UNKNOWN_MARKING" -> "CROSSING_UNKNOWN_MARKING"
                        else -> if (side == "left") "LANE_CHANGE_LEFT" else "LANE_CHANGE_RIGHT"
                    }
                    events += LaneEvent(kind = kind, tNs = firstNs, side = side, severity = sev)
                    setEmitted(true)
                    setSignChangeNs(null)
                }
            } else {
                // Flicker / reverse before persistence — ignore.
                setSignChangeNs(null)
                setFirstNs(null)
                setTarget(0)
                setEmitted(false)
            }
        }
        return events
    }

    private fun sign(v: Double): Int = when {
        v > 1e-9 -> 1
        v < -1e-9 -> -1
        else -> 0
    }
}
