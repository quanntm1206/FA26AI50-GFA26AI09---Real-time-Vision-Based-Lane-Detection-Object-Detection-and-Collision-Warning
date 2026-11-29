package com.fa26ai71.adas.proto

/**
 * amendment 80 addendum_80g: the focal length in pixels of this phone's back camera, from the data the manufacturer puts in
 * CameraCharacteristics (lens focal length, sensor size). Live camera only; replays keep the A73 constant of their clips.
 * It assumes the stream is a centre crop of the full sensor; a phone that crops more (stabilisation, binning quirks) is not
 * detected, so the Settings focal override stays.
 */
data class CameraOptics(
    /** Focal length in pixels of the active array. */
    val fxActivePx: Double,
    val activeW: Int,
    val activeH: Int,
) {
    /** Focal length for a landscape [frameW] x [frameH] stream: the sensor is scaled until it fills the frame, then cropped. */
    fun fyFor(frameW: Int, frameH: Int): Double? {
        if (frameW <= 0 || frameH <= 0) return null
        val long = maxOf(frameW, frameH)
        val short = minOf(frameW, frameH)
        val fy = fxActivePx * maxOf(long.toDouble() / activeW, short.toDouble() / activeH)
        // a horizontal field of view outside 40..120 degrees means the data is wrong
        return fy.takeIf { it >= long * MIN_FY_PER_W && it <= long * MAX_FY_PER_W }
    }

    companion object {
        const val MIN_FY_PER_W = 0.2887      // 0.5 / tan(60 deg)
        const val MAX_FY_PER_W = 1.3737      // 0.5 / tan(20 deg)

        /** null when a value is missing or not positive. Sizes in any orientation; the long side is taken as the width. */
        fun of(focalMm: Float?, sensorWmm: Float?, sensorHmm: Float?, pixelW: Int?, pixelH: Int?, activeW: Int?, activeH: Int?): CameraOptics? {
            if (focalMm == null || sensorWmm == null || sensorHmm == null || pixelW == null || pixelH == null) return null
            val sensorLong = maxOf(sensorWmm, sensorHmm).toDouble()
            val pixelLong = maxOf(pixelW, pixelH)
            if (focalMm <= 0f || sensorLong <= 0.0 || pixelLong <= 0) return null
            val aw = maxOf(activeW ?: pixelW, activeH ?: pixelH)
            val ah = minOf(activeW ?: pixelW, activeH ?: pixelH)
            if (aw <= 0 || ah <= 0) return null
            return CameraOptics(focalMm / sensorLong * pixelLong, aw, ah)
        }
    }
}
