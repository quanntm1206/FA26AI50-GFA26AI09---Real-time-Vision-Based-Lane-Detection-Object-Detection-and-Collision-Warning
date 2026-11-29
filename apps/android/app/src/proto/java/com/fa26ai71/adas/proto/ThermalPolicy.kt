package com.fa26ai71.adas.proto

import android.os.PowerManager

enum class ThermalAction {
    RUN,
    PAUSE_INFERENCE,
    STOP,
}

data class ThermalDecision(
    val action: ThermalAction,
    val targetFps: Double,
    val laneEveryNth: Int,
    val reason: String,
)

object ThermalPolicy {
    /** PowerManager.getThermalHeadroom: 1.0 = SEVERE threshold; v4 backs off lane above HI, speeds it up below LO. */
    const val HEADROOM_HI = 1.10f
    const val HEADROOM_LO = 1.05f

    /** Version the app runs by default: v4 passed L1-L3 of phone_lane_thermal_protocol_v4 (2026-11-04) with the highest sustained lane/s. */
    const val APP_DEFAULT_VERSION = 4

    /** v2 (default, phone_thermal_policy_protocol_v2): degrade instead of pausing at SEVERE, 5 FPS at MODERATE. v1 = previous caps. */
    fun decide(
        thermalStatus: Int,
        batteryTempC: Float,
        batteryPct: Int,
        charging: Boolean,
        version: Int = 2,
        headroom: Float = Float.NaN,
        prevLaneEveryNth: Int = 5,
    ): ThermalDecision {
        if (batteryPct <= 15 && !charging) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "battery_low")
        }
        if (batteryTempC >= 45f || thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "critical_or_hot")
        }
        if (version == 8) return v8(thermalStatus, headroom)
        if (version == 9) return capped(thermalStatus, headroom, V9_CAPS, "v9")
        if (version == 10) return v10(thermalStatus, headroom)
        if (version == 7 && thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE && !headroom.isNaN()) {
            return v7(thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE, headroom, prevLaneEveryNth)
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE) {
            return if (version >= 2) {
                // opt-in variants (phone_lane_thermal_protocol_v4): v3 lane/2, v4 lane/2 or /5 by thermal headroom
                // (hysteresis HEADROOM_HI/LO, NaN -> /5 like v2), v5 lane/3, v6 2.0 FPS lane/2
                when (version) {
                    3 -> ThermalDecision(ThermalAction.RUN, 2.5, 2, "severe_degraded")
                    4 -> {
                        val nth = when {
                            headroom.isNaN() -> 5
                            headroom >= HEADROOM_HI -> 5
                            headroom < HEADROOM_LO -> 2
                            else -> prevLaneEveryNth
                        }
                        ThermalDecision(ThermalAction.RUN, 2.5, nth, "severe_headroom")
                    }
                    5 -> ThermalDecision(ThermalAction.RUN, 2.5, 3, "severe_degraded")
                    6 -> ThermalDecision(ThermalAction.RUN, 2.0, 2, "severe_degraded")
                    else -> ThermalDecision(ThermalAction.RUN, 2.5, 5, "severe_degraded")
                }
            } else {
                ThermalDecision(ThermalAction.PAUSE_INFERENCE, 0.0, Int.MAX_VALUE, "severe")
            }
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) {
            return ThermalDecision(ThermalAction.RUN, if (version >= 2) 5.0 else 3.0, 5, "moderate")
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT) {
            return ThermalDecision(ThermalAction.RUN, 6.0, 3, "light")
        }
        return ThermalDecision(ThermalAction.RUN, 8.0, 3, "none")
    }

    /** v8 (app_fps_protocol_v1 L4): caps by status, one step lower when PowerManager.getThermalHeadroom >= this. */
    const val V8_HEADROOM_STEP = 0.95f
    private val V8_CAPS = doubleArrayOf(15.0, 12.0, 10.0, 5.0, 2.5)

    /**
     * v8: NONE 15 / LIGHT 12 / MODERATE 10 / SEVERE 5 FPS (index 0..3 of [V8_CAPS]); headroom >= [V8_HEADROOM_STEP] moves one step
     * down (SEVERE -> 2.5). Lane every 3 frames at NONE / LIGHT, every 5 at MODERATE / SEVERE. STOP rules are checked by the caller
     * first; NaN headroom = status only. Opt-in until L3 passes 3/3 (user 2026-11-11).
     */
    private fun v8(thermalStatus: Int, headroom: Float): ThermalDecision = capped(thermalStatus, headroom, V8_CAPS, "v8")

    /**
     * v9 (app_fps_protocol_v1 amendment 1e, user 2026-11-12 "tăng cap cho F11"): v8 rules with caps NONE 20 / LIGHT 17 / MODERATE 12 /
     * SEVERE 5 (headroom step -> 2.5). Evidence: F11U_r1 (HTP lane, uncapped) 15.4 FPS for 1200 s on battery, LIGHT at most, battery
     * <= 34.2 C, while F11_r1 under the v8 cap 15 reached only 10.8.
     */
    private val V9_CAPS = doubleArrayOf(20.0, 17.0, 12.0, 5.0, 2.5)

    /**
     * v10 (app_fps_protocol_v1 amendment 18, G3): v9 with ONE change, the MODERATE headroom step goes to 10 FPS instead of 5. Evidence: in
     * MODERATE the A73 headroom sits at ~0.95 (= [V8_HEADROOM_STEP]) and v9 dropped the cap 12 -> 5 for most of the D13 runs (5.6 Hz).
     */
    fun v10(thermalStatus: Int, headroom: Float): ThermalDecision {
        val d = capped(thermalStatus, headroom, V9_CAPS, "v10")
        val moderate = thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE && thermalStatus < PowerManager.THERMAL_STATUS_SEVERE
        return if (moderate && d.reason.endsWith("_headroom")) d.copy(targetFps = V10_MODERATE_HEADROOM_FPS) else d
    }
    const val V10_MODERATE_HEADROOM_FPS = 10.0

    private fun capped(thermalStatus: Int, headroom: Float, caps: DoubleArray, tag: String): ThermalDecision {
        val (level, name) = when {
            thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> 3 to "severe"
            thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE -> 2 to "moderate"
            thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT -> 1 to "light"
            else -> 0 to "none"
        }
        val step = !headroom.isNaN() && headroom >= V8_HEADROOM_STEP
        val fps = caps[level + if (step) 1 else 0]
        return ThermalDecision(ThermalAction.RUN, fps, if (level >= 2) 5 else 3, "${tag}_$name" + if (step) "_headroom" else "")
    }

    /** v7 band (phone_lane_release_protocol_v1, from the A73 headroom logged under SEVERE: 0.78-1.09). */
    const val V7_LO = 0.90f
    const val V7_HI = 0.95f
    /** headroom at or above this: back the detector off as well (2.0 FPS, lane/5). */
    const val V7_BACKOFF = 1.0f
    private const val V7_DEADBAND = 0.003f

    /**
     * v7: at MODERATE / SEVERE with a valid headroom, lane spacing follows headroom continuously:
     * < LO lane/2, LO..HI split in thirds -> lane/3, /4, /5, >= HI lane/5, >= BACKOFF 2.0 FPS lane/5.
     * FPS cap 5.0 at MODERATE, 2.5 at SEVERE. Within DEADBAND of a level boundary the previous spacing is kept.
     * NaN headroom falls back to v2 (handled by the caller); STOP rules are checked before this.
     */
    private fun v7(severe: Boolean, h: Float, prevNth: Int): ThermalDecision {
        if (h >= V7_BACKOFF) return ThermalDecision(ThermalAction.RUN, 2.0, 5, "v7_backoff")
        fun level(x: Float): Int {
            if (x < V7_LO) return 2
            if (x >= V7_HI) return 5
            val step = (V7_HI - V7_LO) / 3f
            return (3 + ((x - V7_LO) / step).toInt()).coerceAtMost(5)
        }
        val target = level(h)
        val nth = if (prevNth in 2..5 && target != prevNth &&
            (level(h - V7_DEADBAND) == prevNth || level(h + V7_DEADBAND) == prevNth)
        ) prevNth else target
        return ThermalDecision(ThermalAction.RUN, if (severe) 2.5 else 5.0, nth, if (severe) "v7_severe" else "v7_moderate")
    }
}
