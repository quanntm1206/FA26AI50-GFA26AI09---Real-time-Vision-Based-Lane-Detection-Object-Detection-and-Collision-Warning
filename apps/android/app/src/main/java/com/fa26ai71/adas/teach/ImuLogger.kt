package com.fa26ai71.adas.teach

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import java.util.Locale

/** Raw gyroscope + accelerometer at ~50 Hz (SENSOR_DELAY_GAME) to a session sink, on its own thread. */
class ImuLogger(context: Context, private val sink: (String) -> Unit) : SensorEventListener {
    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyro = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accel = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private var thread: HandlerThread? = null
    val available: String get() = listOfNotNull(gyro?.let { "gyro" }, accel?.let { "accel" }).joinToString("+").ifEmpty { "none" }

    fun start() {
        val t = HandlerThread("imu").also { it.start() }
        thread = t
        val h = Handler(t.looper)
        gyro?.let { manager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, h) }
        accel?.let { manager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, h) }
    }

    fun stop() {
        manager.unregisterListener(this)
        thread?.quitSafely(); thread = null
    }

    override fun onSensorChanged(e: SensorEvent) {
        val name = if (e.sensor.type == Sensor.TYPE_GYROSCOPE) "gyro" else "accel"
        sink("${e.timestamp},$name," + "%.5f,%.5f,%.5f".format(Locale.US, e.values[0], e.values[1], e.values[2]))
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
