package com.fa26ai71.adas.teach

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import com.fa26ai71.adas.BuildConfig
import java.io.BufferedWriter
import java.io.OutputStreamWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * One recording session = Documents/LaneTeach/<id>/{session.json, camera.json, teach_profile.json, frames.csv, gps.csv,
 * imu.csv, health.csv} (+ the MP4 written by CameraX to Movies/LaneTeach/LaneTeach_<id>.mp4) on the chosen storage volume.
 * All CSV elapsed_ns columns share SystemClock.elapsedRealtimeNanos, so rows join across files and to the video via video_ms.
 */
class SessionRecorder(private val context: Context, val storage: StorageTarget = StorageTarget.PRIMARY) {
    val id: String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val folder = Environment.DIRECTORY_DOCUMENTS + "/" + BuildConfig.APP_DIR + "/" + id

    /** Append-only CSV inside the session folder; thread-safe, flushed every [flushEvery] rows and on close. */
    inner class CsvSink(name: String, header: String, private val flushEvery: Int) {
        private var w: BufferedWriter? = BufferedWriter(OutputStreamWriter(context.contentResolver.openOutputStream(create(name, "text/csv"), "w")!!))
        var rows = 0L
            private set

        init { w!!.write(header); w!!.newLine() }

        @Synchronized fun row(line: String) {
            val out = w ?: return
            out.write(line); out.newLine()
            rows += 1
            if (rows % flushEvery == 0L) out.flush()
        }

        @Synchronized fun close() { w?.flush(); w?.close(); w = null }
    }

    private val sinks = mutableListOf<CsvSink>()
    private var frames: CsvSink? = null
    private var gps: CsvSink? = null
    private var imu: CsvSink? = null
    private var health: CsvSink? = null
    private var marking: CsvSink? = null
    val rows: Long get() = frames?.rows ?: 0L
    val gpsRows: Long get() = gps?.rows ?: 0L
    val imuRows: Long get() = imu?.rows ?: 0L

    private fun create(name: String, mime: String): Uri {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, folder)
        }
        return context.contentResolver.insert(MediaStore.Files.getContentUri(storage.volume), values) ?: error("cannot create $name")
    }

    fun writeText(name: String, text: String, mime: String = "application/json") {
        context.contentResolver.openOutputStream(create(name, mime), "w")!!.use { it.write(text.toByteArray()) }
    }

    private fun open(name: String, header: String, flushEvery: Int) = CsvSink(name, header, flushEvery).also { sinks += it }

    fun openAll() {
        frames = open("frames.csv", HEADER, 50)
        gps = open("gps.csv", GPS_HEADER, 10)
        imu = open("imu.csv", IMU_HEADER, 500)
        health = open("health.csv", HEALTH_HEADER, 1)
        if (BuildConfig.MARKING) marking = open("marking.csv", com.fa26ai71.adas.marking.MarkingRuntime.CSV_HEADER, 20)
    }

    fun frame(line: String) = frames?.row(line)
    fun gps(line: String) = gps?.row(line)
    fun imu(line: String) = imu?.row(line)
    fun health(line: String) = health?.row(line)
    fun marking(line: String) = marking?.row(line)

    fun close() {
        sinks.forEach { it.close() }
        sinks.clear(); frames = null; gps = null; imu = null; health = null; marking = null
    }

    companion object {
        const val HEADER = "elapsed_ns,image_ts_ns,frame,infer_ms,n_lines,state,left_progress,right_progress,pitch_deg,roll_deg," +
            "speed_mps,video_ms,event,lines"

        /** One row per GPS fix; elapsed_ns is the fix's elapsedRealtimeNanos (same clock as frames.csv elapsed_ns). */
        const val GPS_HEADER = "elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms"

        /** sensor = gyro (rad/s, device axes) | accel (m/s^2, incl. gravity); elapsed_ns = SensorEvent.timestamp. */
        const val IMU_HEADER = "elapsed_ns,sensor,x,y,z"

        const val HEALTH_HEADER = "elapsed_ns,video_ms,battery_pct,battery_temp_c,plugged,current_ma,thermal_status,free_gb,infer_ms,model_on"

        /** Lines as "x:y x:y ...|x:y ..." (analysis pixels, 1 decimal). */
        fun encodeLines(lines: List<List<Pt>>): String =
            lines.joinToString("|") { l -> l.joinToString(" ") { "%.1f:%.1f".format(Locale.US, it.x, it.y) } }
    }
}
