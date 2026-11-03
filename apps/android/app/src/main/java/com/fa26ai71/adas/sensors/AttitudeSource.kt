package com.fa26ai71.adas.sensors

enum class AttitudeSource {
    GAME_ROTATION_VECTOR,
    GYRO_ACCELEROMETER,
    VISION_ONLY,
}

object AttitudeSourceSelector {
    fun select(
        hasGameRotationVector: Boolean,
        hasGyroscope: Boolean,
        hasAccelerometer: Boolean,
    ): AttitudeSource = when {
        hasGameRotationVector -> AttitudeSource.GAME_ROTATION_VECTOR
        hasGyroscope && hasAccelerometer -> AttitudeSource.GYRO_ACCELEROMETER
        else -> AttitudeSource.VISION_ONLY
    }
}
