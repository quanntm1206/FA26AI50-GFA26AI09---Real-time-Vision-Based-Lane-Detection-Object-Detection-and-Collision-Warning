package com.fa26ai71.adas.proto

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class RunLogger(context: Context, mode: String, modelSha: String, settings: JSONObject, lanesCsv: Boolean = false) {
    val dir: File
    private val metrics: java.io.PrintWriter
    private val events: java.io.PrintWriter
    private val thermal: java.io.PrintWriter
    private val tracks: java.io.PrintWriter
    /** lanes.csv, only for lane_smooth=v2 runs (see [LanesCsv]); null otherwise. */
    private val lanes: java.io.PrintWriter?
    private var lastLaneSeq = 0L

    init {
        val root = context.getExternalFilesDir(com.fa26ai71.adas.BuildConfig.APP_DIR) ?: File(context.filesDir, com.fa26ai71.adas.BuildConfig.APP_DIR)
        root.mkdirs()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        dir = File(root, stamp).also { it.mkdirs() }
        File(dir, "run.json").writeText(
            JSONObject()
                .put("mode", mode)
                .put("model_sha", modelSha)
                .put("settings", settings)
                // both clocks at the same instant, to join metrics t_ns with host thermal_host.csv (elapsed realtime)
                .put("clock_nano_time_ns", System.nanoTime())
                .put("clock_elapsed_realtime_ns", android.os.SystemClock.elapsedRealtimeNanos())
                .toString(2),
        )
        metrics = File(dir, "metrics.csv").printWriter()
        metrics.println(
            "t_ns,frame_id,det_ms,lane_ms,total_ms,speed_mps,range_m,state,ttc_s,vt_label,vt_conf,vt_ms," +
                "mark_left,mark_right,margin_left_m,margin_right_m,lane_state,lane_event,mark_ms,lane_events_ms," +
                "video_ms,lane_seq,lane_src_t_ns,lane_age_ms,lane_every_nth,lane_model,dropped_frames," +
                PerfStages.csvHeader(),
        )
        events = File(dir, "events.csv").printWriter()
        events.println("t_ns,kind,detail")
        thermal = File(dir, "thermal.csv").printWriter()
        thermal.println("t_ns,thermal_status,battery_temp_c,battery_level,fps_cap,headroom,lane_every_nth,current_now,voltage_mv,power_mw")
        tracks = File(dir, "tracks.csv").printWriter()
        tracks.println(TracksCsv.HEADER)
        lanes = if (lanesCsv) File(dir, "lanes.csv").printWriter().also { it.println(LanesCsv.HEADER) } else null
    }

    /** One row per new lane result: written only when [seq] differs from the last written one (seq 0 = no result yet); flushed. */
    @Synchronized fun laneRow(seq: Long, row: () -> String) {
        val w = lanes ?: return
        if (seq <= 0L || seq == lastLaneSeq) return
        lastLaneSeq = seq
        w.println(row())
        w.flush()
    }

    /** All rows of one processed frame (TracksCsv.row); flushed per frame. */
    @Synchronized fun trackRows(rows: List<String>) {
        if (rows.isEmpty()) return
        rows.forEach { tracks.println(it) }
        tracks.flush()
    }

    /** amendment 77 (two_tier on): naive.csv, opened on the first row (runs with two_tier off have no such file). */
    private var naive: java.io.PrintWriter? = null
    @Synchronized fun naiveRow(row: String) {
        val w = naive ?: File(dir, "naive.csv").printWriter().also { it.println(NaiveShadow.CSV_HEADER); naive = it }
        w.println(row)
        w.flush()
    }

    /** calib.csv: the online camera height estimate about once per second, opened on the first row. */
    private var calib: java.io.PrintWriter? = null
    @Synchronized fun calibRow(row: String) {
        val w = calib ?: File(dir, "calib.csv").printWriter().also { it.println(CALIB_HEADER); calib = it }
        w.println(row)
        w.flush()
    }

    /** gps.csv (live camera only): one row per location fix; video_ms is relative to video.mp4, so the pair replays in the app. */
    private var gps: java.io.PrintWriter? = null
    @Synchronized fun gpsRow(row: String) {
        val w = gps ?: File(dir, "gps.csv").printWriter().also { it.println(GPS_HEADER); gps = it }
        w.println(row)
        w.flush()
    }

    @Synchronized fun metric(row: String) { metrics.println(row); metrics.flush() }
    @Synchronized fun event(tNs: Long, kind: String, detail: String) {
        events.println(listOf(tNs.toString(), kind, detail.replace(",", ";")).joinToString(","))
        events.flush()
    }
    /**
     * [currentUa] BatteryManager CURRENT_NOW as reported. The API says µA, but the A73 (SM-A736B) reports mA (matches
     * dumpsys battery current_avg), so power_mw = |mA| x mV / 1000 here; only meaningful when not USB powered.
     */
    @Synchronized fun thermalRow(
        tNs: Long, status: String, tempC: Float, level: Int, fpsCap: Double, headroom: Float, laneNth: Int,
        currentUa: Int? = null, voltageMv: Int? = null,
    ) {
        val powerMw = if (currentUa != null && voltageMv != null && voltageMv > 0) {
            "%.1f".format(java.util.Locale.US, kotlin.math.abs(currentUa.toLong()) * voltageMv / 1e3)
        } else {
            ""
        }
        thermal.println(listOf(tNs, status, "%.1f".format(tempC), level, "%.1f".format(fpsCap), "%.3f".format(headroom), laneNth,
            currentUa ?: "", voltageMv ?: "", powerMw).joinToString(","))
        thermal.flush()
    }

    companion object {
        const val GPS_HEADER =
            "t_ns,video_ms,speed_mps,speed_acc_mps,lat,lon,bearing_deg,accuracy_m,road_way,road_divided,road_dist_m,video_file"
        const val CALIB_HEADER =
            "t_ns,video_ms,pair_frames,row_px,horizon_row_px,lane_width_px,lane_width_assumed_m,cam_h_auto_m,cam_h_setting_m,frame_w,frame_h"
    }

    fun close() {
        runCatching { metrics.close() }
        runCatching { events.close() }
        runCatching { thermal.close() }
        runCatching { tracks.close() }
        runCatching { lanes?.close() }
        runCatching { synchronized(this) { naive?.close() } }
        runCatching { synchronized(this) { calib?.close() } }
        runCatching { synchronized(this) { gps?.close() } }
    }
}
