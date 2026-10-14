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
    fun decide(
        thermalStatus: Int,
        batteryTempC: Float,
        batteryPct: Int,
        charging: Boolean,
    ): ThermalDecision {
        if (batteryPct <= 15 && !charging) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "battery_low")
        }
        if (batteryTempC >= 45f || thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL) {
            return ThermalDecision(ThermalAction.STOP, 0.0, Int.MAX_VALUE, "critical_or_hot")
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE) {
            return ThermalDecision(ThermalAction.PAUSE_INFERENCE, 0.0, Int.MAX_VALUE, "severe")
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) {
            return ThermalDecision(ThermalAction.RUN, 3.0, 5, "moderate")
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT) {
            return ThermalDecision(ThermalAction.RUN, 6.0, 3, "light")
        }
        return ThermalDecision(ThermalAction.RUN, 8.0, 3, "none")
    }
}
