package com.fa26ai71.adas.proto

import kotlin.math.roundToInt

/**
 * app_fps_protocol_v1 amendment 1g (variant F13): lane spacing from ego speed. On a straight road the lane lines barely move in the
 * image while the car drives along them; they move with lateral offset / heading, whose change is bounded by distance travelled.
 * So the lane runs once per [DIST_M] of travel: N = round(DIST_M / v * fps), clamped to [MIN_N, MAX_N]; no speed (no GPS / SIM yet)
 * or no FPS estimate -> [FALLBACK_N]. The thermal policy's own spacing still wins when larger (heat protection kept).
 *
 * Amendment 4 (L3, `lane_every_max`): an optional cap on the spacing, applied after the policy floor rule above. 0 = no cap (as before),
 * else [MIN_N]..[MAX_N]. The cap is applied to the result of max(policy N, speed N), so it deliberately lowers a larger policy spacing
 * as well (more lane inferences, more heat); the policy's pause / STOP decisions are not touched by it.
 */
object LaneSchedule {
    const val DIST_M = 3.0
    const val MIN_N = 2
    const val MAX_N = 8
    const val FALLBACK_N = 3
    /** below this the car is treated as moving at it (stopped / creeping: lane at MAX_N spacing, never divide by ~0) */
    const val MIN_SPEED_MPS = 0.5
    /** lane_every_max value meaning "no cap" */
    const val NO_CAP = 0

    fun everyNth(speedMps: Double?, fps: Double): Int {
        if (speedMps == null || speedMps.isNaN() || fps.isNaN() || fps <= 0.0) return FALLBACK_N
        val n = (DIST_M / maxOf(speedMps, MIN_SPEED_MPS) * fps).roundToInt()
        return n.coerceIn(MIN_N, MAX_N)
    }

    /** True for a valid lane_every_max: [NO_CAP] or a spacing in [MIN_N]..[MAX_N]. */
    fun isValidCap(cap: Int): Boolean = cap == NO_CAP || cap in MIN_N..MAX_N

    /** [n] limited to [cap] (lane_every_max); [NO_CAP] leaves it unchanged. */
    fun capped(n: Int, cap: Int): Int {
        require(isValidCap(cap)) { "lane_every_max $cap" }
        return if (cap == NO_CAP) n else minOf(n, cap)
    }

    /**
     * Spacing to apply: the speed-based N, but never denser than the thermal policy asks (floor rule), then limited to [cap]
     * (lane_every_max, default [NO_CAP] = the F13 behaviour).
     */
    fun withPolicy(policyN: Int, speedMps: Double?, fps: Double, cap: Int = NO_CAP): Int =
        capped(maxOf(policyN, everyNth(speedMps, fps)), cap)
}
