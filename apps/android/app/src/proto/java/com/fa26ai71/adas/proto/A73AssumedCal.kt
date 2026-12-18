package com.fa26ai71.adas.proto

/**
 * amendment 80 addendum_80i: the wheel-path calibration an interactive video replay uses (presentation only, assumed, not measured).
 * Vehicle width 1.8 m, camera on the vehicle's centre line; horizon row, centre column and camera height = the median of the five
 * 2026-10-04 morning A73 segments (E:/week_runs/calib_a73.json, estimated from the footage). A ground point X m to the side shows at
 * x = cx + X (y - v0) / H, so the bottom-row wheel points need no focal length.
 */
object A73AssumedCal {
    const val IMAGE_W = 1920
    const val IMAGE_H = 1080
    const val CX_PX = 1046.1
    const val V0_PX = 485.2
    const val CAM_H_M = 1.31
    const val HALF_WIDTH_M = 0.9

    fun result(): VirtualLaneCalibration.Result {
        val half = HALF_WIDTH_M * (IMAGE_H - V0_PX) / CAM_H_M
        return VirtualLaneCalibration.Result(
            CX_PX.toFloat(), V0_PX.toFloat(), (CX_PX - half).toFloat(), (CX_PX + half).toFloat(), IMAGE_W, IMAGE_H,
        )
    }
}
