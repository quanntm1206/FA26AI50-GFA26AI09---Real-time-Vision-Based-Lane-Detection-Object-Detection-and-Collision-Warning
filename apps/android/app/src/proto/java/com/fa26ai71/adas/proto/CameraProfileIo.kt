package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject

/** Load camera-profile-v1 JSON (optionally already merged with calibration sidecar). */
object CameraProfileIo {
    const val BUNDLED_ASSET = "camera/a73_20261004_084053.json"

    fun fromJson(json: String): CameraProfile = fromJson(JSONObject(json))

    fun fromJson(root: JSONObject): CameraProfile {
        val dist = root.getJSONArray("distortion_coefficients")
        val coeffs = DoubleArray(dist.length()) { dist.getDouble(it) }
        return CameraProfile(
            cameraId = root.getString("camera_id"),
            imageWidth = root.getInt("image_width"),
            imageHeight = root.getInt("image_height"),
            fx = root.getDouble("fx"),
            fy = root.getDouble("fy"),
            cx = root.getDouble("cx"),
            cy = root.getDouble("cy"),
            distortionCoefficients = coeffs,
            cameraHeightM = root.getDouble("camera_height_m"),
            cameraPitchDeg = root.getDouble("camera_pitch_deg"),
            cameraYawDeg = root.getDouble("camera_yaw_deg"),
            cameraRollDeg = root.getDouble("camera_roll_deg"),
            cameraOffsetFromVehicleCenterM = root.getDouble("camera_offset_from_vehicle_center_m"),
            calibrationMethod = root.getString("calibration_method"),
            calibrationError = root.getDouble("calibration_error"),
        )
    }

    /** Merge optional sidecar pitch/yaw/height overrides into a base profile object. */
    fun mergeSidecar(base: JSONObject, sidecar: JSONObject?): JSONObject {
        if (sidecar == null) return base
        val out = JSONObject(base.toString())
        if (sidecar.has("camera_pitch_deg") && !sidecar.isNull("camera_pitch_deg")) {
            out.put("camera_pitch_deg", sidecar.getDouble("camera_pitch_deg"))
        }
        if (sidecar.has("camera_yaw_deg") && !sidecar.isNull("camera_yaw_deg")) {
            out.put("camera_yaw_deg", sidecar.getDouble("camera_yaw_deg"))
        }
        if (sidecar.has("camera_height_m") && !sidecar.isNull("camera_height_m")) {
            out.put("camera_height_m", sidecar.getDouble("camera_height_m"))
        }
        // Nested pitch_calibration / yaw_calibration may store the fitted values used to rewrite the base.
        sidecar.optJSONObject("pitch_calibration")?.optDouble("fitted_pitch_deg", Double.NaN)?.let { v ->
            if (v.isFinite()) out.put("camera_pitch_deg", v)
        }
        sidecar.optJSONObject("yaw_calibration")?.optDouble("fitted_yaw_deg", Double.NaN)?.let { v ->
            if (v.isFinite()) out.put("camera_yaw_deg", v)
        }
        return out
    }

    fun toJson(profile: CameraProfile): JSONObject {
        val dist = JSONArray()
        for (c in profile.distortionCoefficients) dist.put(c)
        return JSONObject()
            .put("schema", "camera-profile-v1")
            .put("camera_id", profile.cameraId)
            .put("image_width", profile.imageWidth)
            .put("image_height", profile.imageHeight)
            .put("fx", profile.fx)
            .put("fy", profile.fy)
            .put("cx", profile.cx)
            .put("cy", profile.cy)
            .put("distortion_coefficients", dist)
            .put("camera_height_m", profile.cameraHeightM)
            .put("camera_pitch_deg", profile.cameraPitchDeg)
            .put("camera_yaw_deg", profile.cameraYawDeg)
            .put("camera_roll_deg", profile.cameraRollDeg)
            .put("camera_offset_from_vehicle_center_m", profile.cameraOffsetFromVehicleCenterM)
            .put("calibration_method", profile.calibrationMethod)
            .put("calibration_error", profile.calibrationError)
    }
}
