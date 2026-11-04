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
    /** v2 (default, phone_thermal_policy_protocol_v2): degrade instead of pausing at SEVERE, 5 FPS at MODERATE. v1 = previous caps. */
    fun decide(
        thermalStatus: Int,
        batteryTempC: Float,
        batteryPct: Int,
        charging: Boolean,
        version: Int = 2,
    ): ThermalDecision {
        if (batteryPct <= 15 && !charging) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "battery_low")
        }
        if (batteryTempC >= 45f || thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "critical_or_hot")
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE) {
            return if (version >= 2) {
                // v3 (opt-in, phone_thermal_policy_protocol_v3): lane every 2nd frame at SEVERE
                ThermalDecision(ThermalAction.RUN, 2.5, if (version >= 3) 2 else 5, "severe_degraded")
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
