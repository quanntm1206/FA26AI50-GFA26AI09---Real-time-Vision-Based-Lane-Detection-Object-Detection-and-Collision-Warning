package com.fa26ai71.adas.teach

import android.hardware.camera2.CameraCharacteristics
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraInfo
import androidx.camera.core.ResolutionInfo
import org.json.JSONArray
import org.json.JSONObject

/**
 * camera.json: what the bound back camera reports (focal length, sensor size, intrinsics/distortion when exposed) plus the
 * resolution and crop actually chosen for each stream. Values the HAL leaves as zeros are recorded as-is; a checkerboard
 * calibration recorded with the same app settings is the authoritative intrinsics source.
 */
object CameraInfoDump {
    @OptIn(ExperimentalCamera2Interop::class)
    fun json(info: CameraInfo, streams: Map<String, ResolutionInfo?>, videoStabilization: String): String {
        val c2 = Camera2CameraInfo.from(info)
        fun <T> get(key: CameraCharacteristics.Key<T>): T? = runCatching { c2.getCameraCharacteristic(key) }.getOrNull()
        fun floats(a: FloatArray?) = a?.let { JSONArray(it.map { v -> v.toDouble() }) } ?: JSONObject.NULL
        val o = JSONObject()
            .put("schema", "laneteach-camera-v1")
            .put("camera_id", c2.cameraId)
            .put("hardware_level", get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL) ?: JSONObject.NULL)
            .put("focal_lengths_mm", floats(get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)))
            .put("sensor_physical_size_mm", get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.let { JSONArray(listOf(it.width.toDouble(), it.height.toDouble())) } ?: JSONObject.NULL)
            .put("pixel_array_size", get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let { JSONArray(listOf(it.width, it.height)) } ?: JSONObject.NULL)
            .put("active_array", get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)?.let { JSONArray(listOf(it.left, it.top, it.right, it.bottom)) } ?: JSONObject.NULL)
            .put("intrinsics_fx_fy_cx_cy_s", floats(get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)))
            .put("distortion_k1_k2_k3_p1_p2", floats(get(CameraCharacteristics.LENS_DISTORTION)))
            .put("sensor_orientation_deg", get(CameraCharacteristics.SENSOR_ORIENTATION) ?: JSONObject.NULL)
            .put("ois_modes", get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.let { JSONArray(it.toList()) } ?: JSONObject.NULL)
            .put("video_stabilization_requested", videoStabilization)
            .put("zoom_ratio", info.zoomState.value?.zoomRatio?.toDouble() ?: JSONObject.NULL)
        val s = JSONObject()
        for ((name, r) in streams) {
            s.put(name, r?.let {
                JSONObject().put("width", it.resolution.width).put("height", it.resolution.height)
                    .put("crop", JSONArray(listOf(it.cropRect.left, it.cropRect.top, it.cropRect.right, it.cropRect.bottom)))
                    .put("rotation_deg", it.rotationDegrees)
            } ?: JSONObject.NULL)
        }
        o.put("streams", s)
        return o.toString(2)
    }
}
