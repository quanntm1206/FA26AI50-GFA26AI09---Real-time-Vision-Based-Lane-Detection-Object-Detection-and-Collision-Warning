package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.MarkDecision
import com.fa26ai71.adas.marking.MarkingCore
import com.fa26ai71.adas.marking.Polyline
import com.fa26ai71.adas.teach.Pt
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * crossing_v1 (protocol `lane_events_protocol_v1` / components_fixed.crossing_v1).
 * Ground projection ports `adas_baselines.lane.intrusion.project_image_points_to_ground`.
 * Lane-change tracking ports `_MultiBoundaryTracker` from `adas_baselines.app.lane_events`.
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
    val trackId: Int = -1,
    val emittedNs: Long = 0L,
)

data class FrameLaneEvents(
    val marginLeftM: Double?,
    val marginRightM: Double?,
    val rawState: String?,
    val heldState: String?,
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
    const val HOLD_NS = 300_000_000L
    const val LC_PERSIST_NS = 500_000_000L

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
        if (t == "solid" || t == "mixed" || m == "double") return "VIOLATION_SOLID"
        if (t == "broken") return "LANE_CHANGE"
        return "CROSSING_UNKNOWN_MARKING"
    }

    /** Port of `_event_severity_and_type`. */
    fun eventTypeAndSeverity(side: String, votedType: String?, votedMultiplicity: String?): Pair<String, String> {
        val direction = if (side == "left") "LEFT" else "RIGHT"
        val sev: String
        val etype: String
        if (votedType == "solid" || votedType == "mixed" || votedMultiplicity == "double") {
            sev = "VIOLATION_SOLID"
            etype = "VIOLATION_SOLID_$direction"
        } else if (votedType == "broken") {
            sev = "LANE_CHANGE"
            etype = "LANE_CHANGE_$direction"
        } else {
            sev = "CROSSING_UNKNOWN_MARKING"
            etype = "CROSSING_UNKNOWN_MARKING_$direction"
        }
        return etype to sev
    }

    fun markingLabel(voted: MarkDecision?): String {
        if (voted?.type == null) return "unknown"
        val mult = if (voted.multiplicity == "double") "double_" else ""
        val color = voted.color ?: "white"
        return "${mult}${voted.type}_$color"
    }

    /** Port of `_margin_to_raw_state` (left crossing/near takes priority over right). */
    fun rawState(marginLeft: Double?, marginRight: Double?): String? {
        if (marginLeft == null && marginRight == null) return null
        val crossingL = marginLeft != null && marginLeft < 0
        val crossingR = marginRight != null && marginRight < 0
        val nearL = marginLeft != null && marginLeft >= 0 && marginLeft < NEAR_M
        val nearR = marginRight != null && marginRight >= 0 && marginRight < NEAR_M
        if (crossingL) return "CROSSING_LEFT"
        if (crossingR) return "CROSSING_RIGHT"
        if (nearL) return "NEAR_LEFT"
        if (nearR) return "NEAR_RIGHT"
        return "CENTERED"
    }

    fun ySign(y: Double): Int = when {
        y > 0.0 -> 1
        y < 0.0 -> -1
        else -> 0
    }
}

private data class MarkingPair(val type: String?, val multiplicity: String?)

private class BoundaryTrack(
    val id: Int,
    var y: Double,
    var lastSeenNs: Long,
    var signBefore: Int,
    var candSign: Int? = null,
    var candStartNs: Long? = null,
    var emitted: Boolean = false,
    var marking: MarkingPair? = null,
    var markingAtCand: MarkingPair? = null,
)

/**
 * Port of `_MultiBoundaryTracker`: greedy nearest-|Δy| association (gate 1.0 m),
 * one-to-one; unmatched observations start tracks; expiry after > 0.5 s unseen.
 */
private class MultiBoundaryTracker {
    private val tracks = ArrayList<BoundaryTrack>()
    private var nextId = 1

    fun reset() {
        tracks.clear()
        nextId = 1
    }

    /** laneIdx → (track, yObs, fit). Does not advance lane-change state. */
    fun associate(observations: List<Triple<Int, Double, BoundaryFit>>, tNs: Long): Map<Int, Triple<BoundaryTrack, Double, BoundaryFit>> {
        data class PairCand(val dy: Double, val ti: Int, val oi: Int)
        val pairs = ArrayList<PairCand>()
        for (ti in tracks.indices) {
            val tr = tracks[ti]
            for (oi in observations.indices) {
                val y = observations[oi].second
                val dy = abs(tr.y - y)
                if (dy <= LaneEventsGeom.TRACK_GATE_M) {
                    pairs += PairCand(dy, ti, oi)
                }
            }
        }
        pairs.sortBy { it.dy }

        val usedT = HashSet<Int>()
        val usedO = HashSet<Int>()
        val matchOiTi = HashMap<Int, Int>()
        for (p in pairs) {
            if (p.ti in usedT || p.oi in usedO) continue
            usedT += p.ti
            usedO += p.oi
            matchOiTi[p.oi] = p.ti
        }

        val laneTo = HashMap<Int, Triple<BoundaryTrack, Double, BoundaryFit>>()
        for (oi in observations.indices) {
            val (laneIdx, y, fit) = observations[oi]
            val tr = if (oi in matchOiTi) {
                tracks[matchOiTi.getValue(oi)]
            } else {
                var initSign = LaneEventsGeom.ySign(y)
                if (initSign == 0) initSign = 1
                val created = BoundaryTrack(
                    id = nextId,
                    y = y,
                    lastSeenNs = tNs,
                    signBefore = initSign,
                )
                nextId += 1
                tracks += created
                created
            }
            laneTo[laneIdx] = Triple(tr, y, fit)
        }
        return laneTo
    }

    /** Update y / last_seen; return pending (track, newSign, candStartNs) emissions. */
    fun advance(
        laneTo: Map<Int, Triple<BoundaryTrack, Double, BoundaryFit>>,
        tNs: Long,
    ): List<Triple<BoundaryTrack, Int, Long>> {
        val pending = ArrayList<Triple<BoundaryTrack, Int, Long>>()
        val seenIds = HashSet<Int>()
        for ((_, triple) in laneTo) {
            val (tr, y, _) = triple
            if (tr.id in seenIds) continue
            seenIds += tr.id
            val emit = advanceTrack(tr, y, tNs)
            if (emit != null) pending += emit
        }
        tracks.removeAll { (tNs - it.lastSeenNs) > LaneEventsGeom.LC_PERSIST_NS }
        return pending
    }

    private fun advanceTrack(tr: BoundaryTrack, y: Double, tNs: Long): Triple<BoundaryTrack, Int, Long>? {
        tr.y = y
        tr.lastSeenNs = tNs
        val sign = LaneEventsGeom.ySign(y)
        if (sign == 0) return null

        if (sign == tr.signBefore) {
            tr.candSign = null
            tr.candStartNs = null
            tr.emitted = false
            tr.markingAtCand = null
            return null
        }

        if (tr.candSign != sign) {
            tr.candSign = sign
            tr.candStartNs = tNs
            tr.emitted = false
            tr.markingAtCand = tr.marking
        }

        val candStart = tr.candStartNs ?: return null
        if (!tr.emitted && (tNs - candStart) >= LaneEventsGeom.LC_PERSIST_NS) {
            tr.emitted = true
            tr.signBefore = sign
            return Triple(tr, sign, candStart)
        }
        return null
    }
}

/** Port of `_HoldFilter`: hold a state for HOLD_NS before switching. */
private class HoldFilter {
    private var current: String? = null
    private var candidate: String? = null
    private var candidateSinceNs: Long = 0L

    fun reset() {
        current = null
        candidate = null
        candidateSinceNs = 0L
    }

    fun push(raw: String?, tNs: Long): String? {
        if (raw != candidate) {
            candidate = raw
            candidateSinceNs = tNs
        }
        if (raw == candidate && (tNs - candidateSinceNs) >= LaneEventsGeom.HOLD_NS) {
            current = raw
        }
        return current
    }
}

/**
 * Stateful crossing / lane-change engine. One instance per live session or bench run.
 */
class LaneEventEngine(private var profile: CameraProfile) {
    private val multi = MultiBoundaryTracker()
    private val hold = HoldFilter()

    fun setProfile(p: CameraProfile) {
        profile = p
    }

    fun reset() {
        multi.reset()
        hold.reset()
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

        val observations = ArrayList<Triple<Int, Double, BoundaryFit>>()
        for (li in lanes.indices) {
            val lane = lanes[li]
            if (lane.size < 2) continue
            val fit = fitLane(lane) ?: continue
            observations += Triple(li, fit.yAt5m, fit)
        }

        val laneTo = multi.associate(observations, tNs)
        // Advance first so cand freezes track.marking from prior frames.
        val pending = multi.advance(laneTo, tNs)

        fun markingPair(mk: MarkDecision?): MarkingPair? {
            if (mk == null) return null
            return MarkingPair(mk.type, mk.multiplicity)
        }

        for ((idx, mk) in listOf(leftIdx to markingLeft, rightIdx to markingRight)) {
            if (idx == null || idx !in laneTo) continue
            val pair = markingPair(mk)
            if (pair != null) {
                laneTo.getValue(idx).first.marking = pair
            }
        }

        fun sideMargin(side: String, idx: Int?): Pair<Double?, BoundaryFit?> {
            if (idx == null || idx !in laneTo) return null to null
            val (_, yTracked, fit) = laneTo.getValue(idx)
            val margin = if (side == "left") {
                yTracked - LaneEventsGeom.HALF_WIDTH_M
            } else {
                -yTracked - LaneEventsGeom.HALF_WIDTH_M
            }
            return margin to fit
        }

        val (marginLeft, leftFit) = sideMargin("left", leftIdx)
        val (marginRight, rightFit) = sideMargin("right", rightIdx)
        val raw = LaneEventsGeom.rawState(marginLeft, marginRight)
        val held = hold.push(raw, tNs)

        val events = ArrayList<LaneEvent>()
        for ((tr, newSign, candStartNs) in pending) {
            // + → − (newSign < 0) = LEFT; − → + (newSign > 0) = RIGHT
            val side = if (newSign < 0) "left" else "right"
            val mkPair = tr.markingAtCand ?: tr.marking
            val (etype, sev) = LaneEventsGeom.eventTypeAndSeverity(
                side,
                mkPair?.type,
                mkPair?.multiplicity,
            )
            events += LaneEvent(
                kind = etype,
                tNs = candStartNs,
                side = side,
                severity = sev,
                trackId = tr.id,
                emittedNs = tNs,
            )
        }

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
}
