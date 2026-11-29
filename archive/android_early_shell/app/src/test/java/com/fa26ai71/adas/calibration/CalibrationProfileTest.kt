package com.fa26ai71.adas.calibration

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class CalibrationProfileTest {
    private val profile = CalibrationProfile(
        calibrationProfileId = "a73-back-1920x1080",
        cameraId = "0",
        imageWidth = 1920,
        imageHeight = 1080,
        fx = 1200.0,
        fy = 1200.0,
        cx = 960.0,
        cy = 540.0,
        cameraHeightM = 1.35,
        cameraPitchDeg = 2.0,
        cameraRollDeg = 0.5,
        cameraYawDeg = 0.0,
        calibrationMethod = "charuco_offline",
        reprojectionErrorPx = 0.7,
        checksumSha256 = "a".repeat(64),
        analysisRotationDegrees = 0,
        stabilizationMode = "OFF",
        cropLeft = 0,
        cropTop = 0,
        cropRight = 1920,
        cropBottom = 1080,
    )

    @Test
    fun `matching runtime camera is valid`() {
        val result = profile.validateFor(
            RuntimeCameraConfig("0", 1920, 1080, mountPitchDeg = 3.0, mountRollDeg = 1.0),
        )

        assertTrue(result.valid)
        assertEquals(emptyList<String>(), result.reasonCodes)
    }

    @Test
    fun `resolution or mount change invalidates metric output`() {
        val result = profile.validateFor(
            RuntimeCameraConfig("0", 1280, 720, mountPitchDeg = 7.0, mountRollDeg = 1.0),
        )

        assertTrue(!result.valid)
        assertTrue("CAMERA_CONFIGURATION_CHANGED" in result.reasonCodes)
        assertTrue("MOUNT_POSE_CHANGED" in result.reasonCodes)
    }

    @Test
    fun `crop rotation or stabilization change invalidates metric output`() {
        val result = profile.validateFor(
            RuntimeCameraConfig(
                cameraId = "0",
                imageWidth = 1920,
                imageHeight = 1080,
                mountPitchDeg = 2.0,
                mountRollDeg = 0.5,
                analysisRotationDegrees = 90,
                stabilizationMode = "PREVIEW_STABILIZATION",
                cropLeft = 10,
                cropTop = 0,
                cropRight = 1910,
                cropBottom = 1080,
            ),
        )

        assertTrue(!result.valid)
        assertTrue("CAMERA_ROTATION_CHANGED" in result.reasonCodes)
        assertTrue("CAMERA_STABILIZATION_CHANGED" in result.reasonCodes)
        assertTrue("CAMERA_CROP_CHANGED" in result.reasonCodes)
    }

    @Test
    fun `placeholder calibration method fails closed`() {
        val result = profile.copy(calibrationMethod = "REPLACE_WITH_MEASURED_METHOD")
            .validateFor(RuntimeCameraConfig("0", 1920, 1080, 2.0, 0.5))

        assertTrue(!result.valid)
        assertTrue("CALIBRATION_METHOD_UNVERIFIED" in result.reasonCodes)
    }

    @Test
    fun `strict json import preserves calibration fields and rejects unknown keys`() {
        val source = """
            {
              "calibration_profile_id": "a73-back-1920x1080",
              "camera_id": "0",
              "image_width": 1920,
              "image_height": 1080,
              "fx": 1200.0,
              "fy": 1201.0,
              "cx": 960.0,
              "cy": 540.0,
              "camera_height_m": 1.35,
              "camera_pitch_deg": 2.0,
              "camera_roll_deg": 0.5,
              "camera_yaw_deg": 0.0,
              "analysis_rotation_degrees": 0,
              "stabilization_mode": "OFF",
              "crop_left": 0,
              "crop_top": 0,
              "crop_right": 1920,
              "crop_bottom": 1080,
              "reprojection_error_px": 0.7,
              "checksum_sha256": "288c40926556888ee3c22cadaa0c05ea153031b098addb8f12f902ce8357db16"
            }
        """.trimIndent()

        assertEquals(1201.0, CalibrationProfile.decodeStrict(source).fy, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            CalibrationProfile.decodeStrict(source.replace("\"fy\": 1201.0", "\"fy\": 1202.0"))
        }
        assertThrows(Exception::class.java) {
            CalibrationProfile.decodeStrict(source.dropLast(1) + ", \"unexpected\": true}")
        }
    }

    @Test
    fun `legacy python camera profile imports without losing projection fields`() {
        val legacy = """
            {
              "camera_id": "0",
              "image_width": 1280,
              "image_height": 720,
              "fx": 1000.0,
              "fy": 1001.0,
              "cx": 640.0,
              "cy": 360.0,
              "distortion_coefficients": [0.1, -0.2, 0.0, 0.0, 0.0],
              "camera_height_m": 1.35,
              "camera_pitch_deg": 2.0,
              "camera_yaw_deg": 0.0,
              "camera_roll_deg": 0.5,
              "camera_offset_from_vehicle_center_m": 0.12,
              "calibration_method": "charuco_offline",
              "calibration_error": 0.8
            }
        """.trimIndent()

        val imported = CalibrationProfile.decodeStrict(legacy)

        assertEquals("0-1280x720", imported.calibrationProfileId)
        assertEquals(5, imported.distortionCoefficients.size)
        assertEquals(0.12, imported.cameraOffsetFromVehicleCenterM, 0.0)
        assertEquals(0.8, imported.reprojectionErrorPx, 0.0)
        assertEquals(64, imported.checksumSha256.length)
        assertEquals(0, imported.analysisRotationDegrees)
        assertEquals("OFF", imported.stabilizationMode)
        assertEquals(1280, imported.cropRight)
        assertEquals(720, imported.cropBottom)
    }
}
