package com.fa26ai71.adas.calibration

import kotlin.math.abs
import java.security.MessageDigest
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

data class RuntimeCameraConfig(
    val cameraId: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val mountPitchDeg: Double,
    val mountRollDeg: Double,
    val analysisRotationDegrees: Int = 0,
    val stabilizationMode: String = "OFF",
    val cropLeft: Int = 0,
    val cropTop: Int = 0,
    val cropRight: Int = imageWidth,
    val cropBottom: Int = imageHeight,
)

data class CalibrationValidation(
    val valid: Boolean,
    val reasonCodes: List<String>,
)

data class CalibrationProfile(
    val calibrationProfileId: String,
    val cameraId: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    val distortionCoefficients: List<Double> = emptyList(),
    val cameraHeightM: Double,
    val cameraPitchDeg: Double,
    val cameraRollDeg: Double,
    val cameraYawDeg: Double,
    val cameraOffsetFromVehicleCenterM: Double = 0.0,
    val calibrationMethod: String = "unspecified",
    val reprojectionErrorPx: Double,
    val checksumSha256: String,
    val analysisRotationDegrees: Int = 0,
    val stabilizationMode: String = "OFF",
    val cropLeft: Int = 0,
    val cropTop: Int = 0,
    val cropRight: Int = imageWidth,
    val cropBottom: Int = imageHeight,
) {
    init {
        require(calibrationProfileId.isNotBlank())
        require(cameraId.isNotBlank())
        require(imageWidth > 0 && imageHeight > 0)
        require(fx.isFinite() && fy.isFinite() && fx > 0.0 && fy > 0.0)
        require(cx.isFinite() && cy.isFinite())
        require(distortionCoefficients.all { it.isFinite() })
        require(cameraHeightM.isFinite() && cameraHeightM > 0.0)
        require(cameraPitchDeg.isFinite() && cameraRollDeg.isFinite() && cameraYawDeg.isFinite())
        require(cameraOffsetFromVehicleCenterM.isFinite())
        require(calibrationMethod.isNotBlank())
        require(reprojectionErrorPx.isFinite() && reprojectionErrorPx >= 0.0)
        require(checksumSha256.matches(Regex("[0-9a-fA-F]{64}")))
        require(analysisRotationDegrees in setOf(0, 90, 180, 270))
        require(stabilizationMode.isNotBlank())
        require(cropLeft >= 0 && cropTop >= 0)
        require(cropRight in (cropLeft + 1)..imageWidth)
        require(cropBottom in (cropTop + 1)..imageHeight)
    }

    fun validateFor(
        runtime: RuntimeCameraConfig,
        maxReprojectionErrorPx: Double = 1.0,
        maxMountDeltaDeg: Double = 3.0,
    ): CalibrationValidation {
        require(maxReprojectionErrorPx >= 0.0)
        require(maxMountDeltaDeg >= 0.0)
        val reasons = mutableListOf<String>()
        if (runtime.cameraId != cameraId || runtime.imageWidth != imageWidth || runtime.imageHeight != imageHeight) {
            reasons += "CAMERA_CONFIGURATION_CHANGED"
        }
        if (runtime.analysisRotationDegrees != analysisRotationDegrees) {
            reasons += "CAMERA_ROTATION_CHANGED"
        }
        if (runtime.stabilizationMode != stabilizationMode) {
            reasons += "CAMERA_STABILIZATION_CHANGED"
        }
        if (
            runtime.cropLeft != cropLeft || runtime.cropTop != cropTop ||
            runtime.cropRight != cropRight || runtime.cropBottom != cropBottom
        ) {
            reasons += "CAMERA_CROP_CHANGED"
        }
        if (reprojectionErrorPx > maxReprojectionErrorPx) {
            reasons += "CALIBRATION_REPROJECTION_ERROR"
        }
        if (calibrationMethod == "unspecified" || calibrationMethod.startsWith("REPLACE_")) {
            reasons += "CALIBRATION_METHOD_UNVERIFIED"
        }
        if (
            abs(runtime.mountPitchDeg - cameraPitchDeg) > maxMountDeltaDeg ||
            abs(runtime.mountRollDeg - cameraRollDeg) > maxMountDeltaDeg
        ) {
            reasons += "MOUNT_POSE_CHANGED"
        }
        return CalibrationValidation(reasons.isEmpty(), reasons)
    }

    companion object {
        private val strictJson = Json {
            ignoreUnknownKeys = false
            explicitNulls = true
        }

        fun decodeStrict(source: String): CalibrationProfile {
            val root = strictJson.parseToJsonElement(source).jsonObject
            val payload = strictJson.decodeFromString<CalibrationProfilePayload>(source)
            payload.checksumSha256?.let { expected ->
                val checksumPayload = JsonObject(root.filterKeys { it != "checksum_sha256" })
                val actual = sha256(canonicalJson(checksumPayload))
                require(expected.equals(actual, ignoreCase = true)) { "calibration checksum mismatch" }
            }
            val reprojectionError = when {
                payload.reprojectionErrorPx != null -> payload.reprojectionErrorPx
                payload.calibrationError != null -> payload.calibrationError
                else -> error("reprojection_error_px or calibration_error is required")
            }
            return CalibrationProfile(
                calibrationProfileId = payload.calibrationProfileId
                    ?: "${payload.cameraId}-${payload.imageWidth}x${payload.imageHeight}",
                cameraId = payload.cameraId,
                imageWidth = payload.imageWidth,
                imageHeight = payload.imageHeight,
                fx = payload.fx,
                fy = payload.fy,
                cx = payload.cx,
                cy = payload.cy,
                distortionCoefficients = payload.distortionCoefficients,
                cameraHeightM = payload.cameraHeightM,
                cameraPitchDeg = payload.cameraPitchDeg,
                cameraRollDeg = payload.cameraRollDeg,
                cameraYawDeg = payload.cameraYawDeg,
                cameraOffsetFromVehicleCenterM = payload.cameraOffsetFromVehicleCenterM,
                calibrationMethod = payload.calibrationMethod,
                reprojectionErrorPx = reprojectionError,
                checksumSha256 = payload.checksumSha256 ?: sha256(source),
                analysisRotationDegrees = payload.analysisRotationDegrees,
                stabilizationMode = payload.stabilizationMode,
                cropLeft = payload.cropLeft,
                cropTop = payload.cropTop,
                cropRight = payload.cropRight ?: payload.imageWidth,
                cropBottom = payload.cropBottom ?: payload.imageHeight,
            )
        }

        private fun sha256(value: String): String = MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(Charsets.UTF_8))
            .joinToString("") { byte -> "%02x".format(byte) }

        private fun canonicalJson(element: JsonElement): String = when (element) {
            is JsonObject -> element.entries
                .sortedBy { it.key }
                .joinToString(prefix = "{", postfix = "}", separator = ",") { (key, value) ->
                    "${asciiJsonString(key)}:${canonicalJson(value)}"
                }
            is JsonArray -> element.joinToString(prefix = "[", postfix = "]", separator = ",") {
                canonicalJson(it)
            }
            JsonNull -> "null"
            is JsonPrimitive -> if (element.isString) asciiJsonString(element.content) else element.content
        }

        private fun asciiJsonString(value: String): String = buildString {
            JsonPrimitive(value).toString().forEach { character ->
                if (character.code > 0x7f) {
                    append("\\u%04x".format(character.code))
                } else {
                    append(character)
                }
            }
        }
    }
}

@Serializable
private data class CalibrationProfilePayload(
    @SerialName("calibration_profile_id") val calibrationProfileId: String? = null,
    @SerialName("camera_id") val cameraId: String,
    @SerialName("image_width") val imageWidth: Int,
    @SerialName("image_height") val imageHeight: Int,
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    @SerialName("distortion_coefficients") val distortionCoefficients: List<Double> = emptyList(),
    @SerialName("camera_height_m") val cameraHeightM: Double,
    @SerialName("camera_pitch_deg") val cameraPitchDeg: Double,
    @SerialName("camera_roll_deg") val cameraRollDeg: Double,
    @SerialName("camera_yaw_deg") val cameraYawDeg: Double,
    @SerialName("camera_offset_from_vehicle_center_m") val cameraOffsetFromVehicleCenterM: Double = 0.0,
    @SerialName("calibration_method") val calibrationMethod: String = "unspecified",
    @SerialName("reprojection_error_px") val reprojectionErrorPx: Double? = null,
    @SerialName("calibration_error") val calibrationError: Double? = null,
    @SerialName("checksum_sha256") val checksumSha256: String? = null,
    @SerialName("analysis_rotation_degrees") val analysisRotationDegrees: Int = 0,
    @SerialName("stabilization_mode") val stabilizationMode: String = "OFF",
    @SerialName("crop_left") val cropLeft: Int = 0,
    @SerialName("crop_top") val cropTop: Int = 0,
    @SerialName("crop_right") val cropRight: Int? = null,
    @SerialName("crop_bottom") val cropBottom: Int? = null,
)
