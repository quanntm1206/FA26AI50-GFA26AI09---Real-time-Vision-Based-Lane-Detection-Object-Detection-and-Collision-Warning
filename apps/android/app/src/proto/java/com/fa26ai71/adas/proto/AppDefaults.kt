package com.fa26ai71.adas.proto

/**
 * Interactive defaults (app opened by a user, no headless extras): app default since amendment 3 (F13), headless runs keep
 * their explicit extras. Decision: app_fps_protocol_v1 amendment_3 default_change_rule, winner F13 (docs/reports/app/app_fps_v1.md).
 * [FpsConfig.fromExtras] defaults and [PROTO_LANE_DEFAULT] (headless) are unchanged, the registered variants F0..F12S rely on them.
 */
object AppDefaults {
    const val LANE_MODEL = "ufldv2s800_htp"
    const val THERMAL_POLICY = "app_v9"
    const val DET_SCHEDULE = "adaptive"
    const val LANE_EVERY = FpsConfig.LANE_EVERY_SPEED
    const val LANE_SMOOTH = "v2"

    fun interactiveFps(): FpsConfig = FpsConfig(
        detSchedule = DET_SCHEDULE,
        laneEvery = LANE_EVERY,
        laneSmooth = LANE_SMOOTH,
        laneLog = false,
    )
}
