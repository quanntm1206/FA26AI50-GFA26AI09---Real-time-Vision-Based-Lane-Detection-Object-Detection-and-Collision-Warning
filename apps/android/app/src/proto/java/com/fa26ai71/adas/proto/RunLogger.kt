package com.fa26ai71.adas.proto

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class RunLogger(context: Context, mode: String, modelSha: String, settings: JSONObject) {
    val dir: File
    private val metrics: java.io.PrintWriter
    private val events: java.io.PrintWriter

    init {
        val root = context.getExternalFilesDir("AdasProto") ?: File(context.filesDir, "AdasProto")
        root.mkdirs()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        dir = File(root, stamp).also { it.mkdirs() }
        File(dir, "run.json").writeText(
            JSONObject()
                .put("mode", mode)
                .put("model_sha", modelSha)
                .put("settings", settings)
                .toString(2),
        )
        metrics = File(dir, "metrics.csv").printWriter()
        metrics.println("t_ns,frame_id,det_ms,lane_ms,total_ms,speed_mps,range_m,state,ttc_s")
        events = File(dir, "events.csv").printWriter()
        events.println("t_ns,kind,detail")
    }

    @Synchronized fun metric(row: String) { metrics.println(row); metrics.flush() }
    @Synchronized fun event(tNs: Long, kind: String, detail: String) {
        events.println(listOf(tNs.toString(), kind, detail.replace(',', ';')).joinToString(","))
        events.flush()
    }

    fun close() {
        runCatching { metrics.close() }
        runCatching { events.close() }
    }
}
