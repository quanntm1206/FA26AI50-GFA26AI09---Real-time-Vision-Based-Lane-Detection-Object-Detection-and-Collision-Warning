package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.LanePlausibility
import com.fa26ai71.adas.marking.VanishingPoint

/**
 * amendment 80: warning for a road user on the path of the right wheels. Prototype feature, no gate, no measured accuracy.
 * The path is the straight-ahead line from the calibrated right-wheel point at the bottom row ([VirtualLaneCalibration.Result.xRight])
 * to the vanishing point. It sees only what the forward camera sees: nothing beside the doors and nothing under the bonnet, so silence
 * never means the right side is clear. Pure logic (no Android), unit tested.
 */
object RightPathGeom {
    const val MARGIN_M = 0.3f
    const val VEHICLE_WIDTH_M = 1.8f
    /** The box bottom must be at least this share of H below the VP row. */
    const val MIN_BELOW_VP = 0.05f
    const val MAX_RANGE_M = 10.0
    /** Without a range: only a box that reaches this row. */
    const val NO_RANGE_MIN_ROW = 0.75f
    const val MIN_HITS = 2
    val CLASSES = setOf("car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian")

    fun edgeX(cal: VirtualLaneCalibration.Result, xBottom: Float, row: Float): Float =
        cal.vpX + (xBottom - cal.vpX) * (row - cal.vpY) / (cal.imageH - cal.vpY)

    /** [cal] must already be scaled to the frame of [t]. */
    fun onPath(cal: VirtualLaneCalibration.Result, t: Track): Boolean {
        if (t.decorative || t.hits < MIN_HITS || t.box.className !in CLASSES) return false
        val h = cal.imageH.toFloat()
        val v = t.box.y2.coerceAtMost(h)
        if (v < cal.vpY + MIN_BELOW_VP * h) return false
        val right = edgeX(cal, cal.xRight, v)
        val width = right - edgeX(cal, cal.xLeft, v)
        if (width <= 0f) return false
        val margin = MARGIN_M / VEHICLE_WIDTH_M * width
        if (t.box.x1 > right + margin || t.box.x2 < right - margin) return false
        // across the centre line = straight ahead (the forward warning's job), not on the right (addendum_80a)
        if (t.box.x1 <= right - width / 2f) return false
        val range = t.rangeM
        return if (range != null) range <= MAX_RANGE_M else v >= NO_RANGE_MIN_ROW * h
    }

    /** Nearest object on the path: the one whose bottom edge is lowest in the image. */
    fun nearest(cal: VirtualLaneCalibration.Result, tracks: List<Track>): Track? =
        tracks.filter { onPath(cal, it) }.maxByOrNull { it.box.y2 }
}

/**
 * addendum_80b: the wheel paths run parallel to the current lane. The calibrated wheel points at the bottom row stay (they hold where the
 * car is in the picture, so an off-centre mount is covered); only the vanishing x follows the ego lane lines, so a camera that is turned a
 * little, or a car at an angle to the lane, no longer draws a path running out of the lane. Straight line only (no bend).
 */
class PathHeading {
    private var vpX: Float? = null
    private var lastLaneS = 0.0

    /** True when the last [update] used the lane direction, false = the calibrated one. */
    var followsLane = false
        private set

    fun reset() {
        vpX = null
        followsLane = false
    }

    /** [cal] scaled to the frame of [lanes]; returns [cal] with the vanishing x to use now. */
    fun update(tS: Double, cal: VirtualLaneCalibration.Result, lanes: List<List<Pair<Float, Float>>>): VirtualLaneCalibration.Result {
        val measured = laneVpX(cal, lanes)
        if (measured != null) {
            val prev = vpX
            vpX = if (prev == null) measured else prev + ALPHA * (measured - prev)
            lastLaneS = tS
        } else if (vpX != null && tS - lastLaneS >= HOLD_S) {
            vpX = null
        }
        val x = vpX
        followsLane = x != null
        return if (x == null) cal else cal.copy(vpX = x)
    }

    companion object {
        const val ALPHA = 0.2f
        const val HOLD_S = 1.0
        /** A lane direction further than this share of W from the calibrated one is not the lane being driven. */
        const val MAX_SHIFT = 0.12f

        fun laneVpX(cal: VirtualLaneCalibration.Result, lanes: List<List<Pair<Float, Float>>>): Float? {
            val yRef = (LanePlausibility.Y_REF_FRAC * cal.imageH).toFloat()
            val centre = (RightPathGeom.edgeX(cal, cal.xLeft, yRef) + RightPathGeom.edgeX(cal, cal.xRight, yRef)) / 2f
            // egoPair splits at half the width it is given: give it the vehicle centre, not the image centre
            val (left, right) = LanePlausibility.egoPair(lanes, 2f * centre, yRef.toDouble())
            val xs = listOfNotNull(left, right)
                .mapNotNull { VanishingPoint.lowerLine(it)?.xAt(cal.vpY.toDouble())?.toFloat() }
                .filter { it.isFinite() && kotlin.math.abs(it - cal.vpX) <= MAX_SHIFT * cal.imageW }
            return if (xs.isEmpty()) null else xs.average().toFloat()
        }
    }
}

/** Debounce and sound policy of amendment 80. */
class RightPathWarning {
    data class Out(
        /** The warning is shown. */
        val active: Boolean,
        val track: Track?,
        /** True on the one frame the warning turns on / off. */
        val started: Boolean = false,
        val ended: Boolean = false,
        /** True on the frame a beep is due. */
        val sound: Boolean = false,
    )

    private var active = false
    private var seenSince: Double? = null
    private var lastSeen = 0.0
    private var lastTrack: Track? = null
    private var soundDone = false
    private var lastSound = -1e9

    fun reset() {
        active = false
        seenSince = null
        lastTrack = null
        soundDone = false
        lastSound = -1e9
    }

    /** [candidate] = the object on the path in this frame or null; [speedMps] null = unknown (shown, never beeps). */
    fun update(tS: Double, candidate: Track?, speedMps: Double?, imminentShown: Boolean): Out {
        val kmh = speedMps?.times(3.6)
        val hit = candidate.takeIf { kmh == null || kmh <= MAX_SPEED_KMH }
        if (hit != null) {
            if (seenSince == null) seenSince = tS
            lastSeen = tS
            lastTrack = hit
        } else if (!active) {
            seenSince = null
        }
        var started = false
        var ended = false
        val since = seenSince
        if (!active && hit != null && since != null && tS - since >= ON_S - EPS) {
            active = true
            started = true
            soundDone = false
        } else if (active && (tS - lastSeen >= OFF_S - EPS || (kmh != null && kmh > MAX_SPEED_KMH))) {
            active = false
            ended = true
            seenSince = null
        }
        // one beep per ON: as soon as the car moves (and no imminent alert is on) while the warning is up
        val sound = active && !soundDone && !imminentShown && kmh != null && kmh > MIN_SOUND_KMH && tS - lastSound >= COOLDOWN_S - EPS
        if (sound) {
            soundDone = true
            lastSound = tS
        }
        return Out(active, if (active || ended) lastTrack else null, started, ended, sound)
    }

    companion object {
        const val ON_S = 0.3
        const val OFF_S = 0.5
        const val MIN_SOUND_KMH = 3.0
        const val MAX_SPEED_KMH = 40.0
        const val COOLDOWN_S = 3.0
        private const val EPS = 1e-6
    }
}
