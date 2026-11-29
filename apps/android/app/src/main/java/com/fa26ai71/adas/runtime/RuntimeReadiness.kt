package com.fa26ai71.adas.runtime

enum class RuntimeUiState {
    READY,
    DEGRADED,
    CALIBRATION_INVALID,
    THERMAL_LIMITED,
}

enum class CalibrationRuntimeState {
    UNKNOWN,
    VALID,
    INVALID,
}

data class RuntimeReadiness(
    val uiState: RuntimeUiState,
    val metricWarningsAllowed: Boolean,
    val reasonCodes: List<String>,
) {
    companion object {
        fun evaluate(
            cameraReady: Boolean,
            calibrationState: CalibrationRuntimeState,
            detectorReady: Boolean,
            laneReady: Boolean,
            pipelineReady: Boolean,
            thermalState: RuntimeThermalState = RuntimeThermalState.NORMAL,
            additionalReasonCodes: List<String> = emptyList(),
        ): RuntimeReadiness {
            val reasons = buildList {
                if (!cameraReady) add("CAMERA_NOT_READY")
                when (calibrationState) {
                    CalibrationRuntimeState.UNKNOWN -> add("CALIBRATION_PENDING")
                    CalibrationRuntimeState.VALID -> Unit
                    CalibrationRuntimeState.INVALID -> add("CALIBRATION_INVALID")
                }
                if (!detectorReady) add("DETECTOR_MODEL_UNAVAILABLE")
                if (!laneReady) add("LANE_MODEL_UNAVAILABLE")
                if (!pipelineReady) add("PIPELINE_NOT_READY")
                when (thermalState) {
                    RuntimeThermalState.NORMAL -> Unit
                    RuntimeThermalState.LIMITED -> add("THERMAL_THROTTLING")
                    RuntimeThermalState.CRITICAL -> add("THERMAL_CRITICAL")
                }
                addAll(additionalReasonCodes)
            }
            val blockersPresent = !cameraReady ||
                calibrationState != CalibrationRuntimeState.VALID ||
                !detectorReady ||
                !laneReady ||
                !pipelineReady
            val metricWarningsAllowed = !blockersPresent && thermalState != RuntimeThermalState.CRITICAL
            val uiState = when {
                !cameraReady || calibrationState == CalibrationRuntimeState.UNKNOWN -> {
                    RuntimeUiState.DEGRADED
                }
                calibrationState == CalibrationRuntimeState.INVALID -> RuntimeUiState.CALIBRATION_INVALID
                thermalState != RuntimeThermalState.NORMAL -> RuntimeUiState.THERMAL_LIMITED
                reasons.isEmpty() -> RuntimeUiState.READY
                else -> RuntimeUiState.DEGRADED
            }
            return RuntimeReadiness(uiState, metricWarningsAllowed, reasons.distinct())
        }
    }
}
