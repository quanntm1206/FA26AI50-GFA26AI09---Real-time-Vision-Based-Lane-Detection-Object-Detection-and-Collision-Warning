package com.fa26ai71.adas.teach

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Mount tilt from the gravity vector (no gimbal lock for a phone standing upright in landscape):
 * pitchDeg = camera axis up/down (device z vs gravity), rollDeg = rotation about the camera axis.
 */
class TiltReader(context: Context) : SensorEventListener {
    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gravity = manager.getDefaultSensor(Sensor.TYPE_GRAVITY)
    private val accel = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val g = FloatArray(3)
    private var have = false

    @Volatile var pitchDeg: Double? = null
        private set
    @Volatile var rollDeg: Double? = null
        private set
    val source: String get() = if (gravity != null) "gravity" else if (accel != null) "accelerometer_lowpass" else "none"

    fun start() {
        (gravity ?: accel)?.let { manager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    fun stop() = manager.unregisterListener(this)

    override fun onSensorChanged(event: SensorEvent) {
        val alpha = if (event.sensor.type == Sensor.TYPE_GRAVITY) 1f else 0.1f
        for (i in 0..2) g[i] = if (have) g[i] + alpha * (event.values[i] - g[i]) else event.values[i]
        have = true
        val n = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).toDouble()
        if (n < 1e-3) return
        pitchDeg = Math.toDegrees(asin((g[2] / n).coerceIn(-1.0, 1.0)))
        rollDeg = Math.toDegrees(atan2(g[1].toDouble(), abs(g[0].toDouble())))
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
