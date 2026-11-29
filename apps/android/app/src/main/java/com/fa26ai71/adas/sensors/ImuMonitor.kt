package com.fa26ai71.adas.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.PI

data class SensorCapabilities(
    val hasGameRotationVector: Boolean,
    val hasGyroscope: Boolean,
    val hasAccelerometer: Boolean,
    val attitudeSource: AttitudeSource,
)

class ImuMonitor(context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gameRotation = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
    private val gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val mountTracker = MountStabilityTracker()

    val capabilities = SensorCapabilities(
        hasGameRotationVector = gameRotation != null,
        hasGyroscope = gyroscope != null,
        hasAccelerometer = accelerometer != null,
        attitudeSource = AttitudeSourceSelector.select(
            hasGameRotationVector = gameRotation != null,
            hasGyroscope = gyroscope != null,
            hasAccelerometer = accelerometer != null,
        ),
    )

    @Volatile
    var latestTimestampNs: Long? = null
        private set

    fun start() {
        listOfNotNull(gameRotation, gyroscope, accelerometer).forEach { sensor ->
            sensorManager.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    fun captureMountReference(): Boolean = mountTracker.captureReference()

    fun mountDelta(): MountDelta? = mountTracker.delta()

    override fun onSensorChanged(event: SensorEvent) {
        latestTimestampNs = event.timestamp
        if (event.sensor.type != Sensor.TYPE_GAME_ROTATION_VECTOR) {
            return
        }
        val rotation = FloatArray(9)
        val orientation = FloatArray(3)
        SensorManager.getRotationMatrixFromVector(rotation, event.values)
        SensorManager.getOrientation(rotation, orientation)
        mountTracker.update(
            pitchDeg = orientation[1] * 180.0 / PI,
            rollDeg = orientation[2] * 180.0 / PI,
            timestampNs = event.timestamp,
        )
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
