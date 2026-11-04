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
}
