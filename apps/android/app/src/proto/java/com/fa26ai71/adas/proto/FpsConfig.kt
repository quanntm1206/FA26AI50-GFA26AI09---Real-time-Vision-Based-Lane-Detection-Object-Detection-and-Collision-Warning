package com.fa26ai71.adas.proto

import org.json.JSONObject

/**
 * app_fps_protocol_v1 amendment 1 headless extras. detSchedule: off | adaptive | fixed (DetSchedule); detEvery: interval of
 * "fixed" (1..3); gpuBackend: auto | opencl | gl (GpuDelegateFactory.Options.setForceBackend; auto = LiteRT's choice);
 * laneEvery: 0 = the thermal policy's lane spacing, else run the lane every N inferred frames (3, 5, 8).
 */
data class FpsConfig(
    val detSchedule: String = "off",
    val detEvery: Int = 1,
    val gpuBackend: String = "auto",
    val laneEvery: Int = 0,
    val laneSmooth: String = "v1",
    /** lane_log (amendment 2): write lanes.csv (one row per lane result) for the per-frame G3; always on with lane_smooth=v2 / v3 */
    val laneLog: Boolean = false,
    /** lane_curve (amendment 4, L1): off = lane points as the cleaner outputs them; on = the cleaner's fitted curve sampled every 10 px */
    val laneCurve: String = "off",
) {
    fun toJson(): JSONObject = JSONObject().put("det_schedule", detSchedule).put("det_every", detEvery)
        .put("gpu_backend", gpuBackend).put("lane_every", if (laneEvery == LANE_EVERY_SPEED) "speed" else laneEvery)
        .put("lane_smooth", laneSmooth).put("lane_log", if (laneLog) "on" else "off").put("lane_curve", laneCurve)

    /** lane_smooth v2 and v3 draw the HUD lanes interpolated between lane results (AdasPipeline.hudLanes); v1 draws the lanes as they are. */
    val hudInterpolation: Boolean get() = laneSmooth == "v2" || laneSmooth == "v3"

    companion object {
        val BACKENDS = setOf("auto", "opencl", "gl")
        /**
         * lane_smooth: v1 = LaneSmoother as in amendment 1d, v2 = hold + length smoothing + HUD interpolation (amendment 2),
         * v3 = per-slot Kalman filter on the cleaner's lane curves (amendment 4, L2)
         */
        val LANE_SMOOTH = setOf("v1", "v2", "v3")
        /** lane_curve (amendment 4, L1): off | on */
        val LANE_CURVE = setOf("off", "on")
        val LANE_EVERY = setOf(0, 3, 5, 8)
        /** lane_every=speed (amendment 1g, F13): spacing from ego speed, LaneSchedule */
        const val LANE_EVERY_SPEED = -1

        fun fromExtras(extras: Map<String, String?>): FpsConfig {
            fun str(k: String) = extras[k]?.trim()?.ifEmpty { null }
            fun int(k: String) = str(k)?.let { requireNotNull(it.toIntOrNull()) { "$k not an integer: $it" } }
            val sched = str("det_schedule") ?: "off"
            require(sched in DetSchedule.MODES) { "det_schedule $sched" }
            val every = int("det_every") ?: 1
            require(every in 1..3) { "det_every $every" }
            val backend = str("gpu_backend") ?: "auto"
            require(backend in BACKENDS) { "gpu_backend $backend" }
            val lane = if (str("lane_every") == "speed") LANE_EVERY_SPEED else int("lane_every") ?: 0
            require(lane in LANE_EVERY || lane == LANE_EVERY_SPEED) { "lane_every $lane" }
            val smooth = str("lane_smooth") ?: "v1"
            require(smooth in LANE_SMOOTH) { "lane_smooth $smooth" }
            val log = str("lane_log") ?: "off"
            require(log == "on" || log == "off") { "lane_log $log" }
            val curve = str("lane_curve") ?: "off"
            require(curve in LANE_CURVE) { "lane_curve $curve" }
            return FpsConfig(sched, every, backend, lane, smooth, log == "on" || smooth == "v2" || smooth == "v3", curve)
        }

        val KEYS = listOf("det_schedule", "det_every", "gpu_backend", "lane_every", "lane_smooth", "lane_log", "lane_curve")
    }
}
