package com.fa26ai71.adas.sensors

import org.junit.Assert.assertEquals
import org.junit.Test

class AttitudeSourceSelectorTest {
    @Test
    fun `game rotation vector has priority`() {
        assertEquals(
            AttitudeSource.GAME_ROTATION_VECTOR,
            AttitudeSourceSelector.select(
                hasGameRotationVector = true,
                hasGyroscope = true,
                hasAccelerometer = true,
            ),
        )
    }

    @Test
    fun `gyro accelerometer fusion falls back to vision only when incomplete`() {
        assertEquals(
            AttitudeSource.GYRO_ACCELEROMETER,
            AttitudeSourceSelector.select(false, true, true),
        )
        assertEquals(
            AttitudeSource.VISION_ONLY,
            AttitudeSourceSelector.select(false, true, false),
        )
    }
}
