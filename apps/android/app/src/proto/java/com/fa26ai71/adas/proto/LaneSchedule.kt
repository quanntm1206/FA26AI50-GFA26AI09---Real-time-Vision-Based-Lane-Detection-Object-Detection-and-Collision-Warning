package com.fa26ai71.adas.proto

import kotlin.math.roundToInt

/**
 * app_fps_protocol_v1 amendment 1g (variant F13): lane spacing from ego speed. On a straight road the lane lines barely move in the
 * image while the car drives along them; they move with lateral offset / heading, whose change is bounded by distance travelled.
 * So the lane runs once per [DIST_M] of travel: N = round(DIST_M / v * fps), clamped to [MIN_N, MAX_N]; no speed (no GPS / SIM yet)
 * or no FPS estimate -> [FALLBACK_N]. The thermal policy's own spacing still wins when larger (heat protection kept).
 */
object LaneSchedule {
    const val DIST_M = 3.0
    const val MIN_N = 2
    const val MAX_N = 8
    const val FALLBACK_N = 3
    /** below this the car is treated as moving at it (stopped / creeping: lane at MAX_N spacing, never divide by ~0) */
    const val MIN_SPEED_MPS = 0.5

    fun everyNth(speedMps: Double?, fps: Double): Int {
        if (speedMps == null || speedMps.isNaN() || fps.isNaN() || fps <= 0.0) return FALLBACK_N
        val n = (DIST_M / maxOf(speedMps, MIN_SPEED_MPS) * fps).roundToInt()
        return n.coerceIn(MIN_N, MAX_N)
    }

    /** Spacing to apply: the speed-based N, but never denser than the thermal policy asks. */
    fun withPolicy(policyN: Int, speedMps: Double?, fps: Double): Int = maxOf(policyN, everyNth(speedMps, fps))
}
