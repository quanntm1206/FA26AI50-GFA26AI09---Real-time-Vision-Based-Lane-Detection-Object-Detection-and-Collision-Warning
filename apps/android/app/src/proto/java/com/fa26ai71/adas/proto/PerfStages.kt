package com.fa26ai71.adas.proto

import android.os.Trace
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/**
 * Per-stage timing for metrics.csv (phone_lane_release_protocol_v1, A3). Each stage keeps its latest duration in ms; the
 * frame row logs the latest value of every stage (lane-thread stages are the latest lane result). [time] also opens a
 * systrace section so a Perfetto capture shows the same names. Detector pre/infer/decode stay inside det_ms (object code
 * is not instrumented).
 */
object PerfStages {
    /** metrics.csv column order (suffix _ms added in the header). */
    val NAMES = listOf(
        "video_convert", "frame", "tracker", "lane_copy", "lane_queue", "lane_pre", "lane_infer", "lane_decode",
    )
    private val last = ConcurrentHashMap<String, Double>()

    inline fun <T> time(name: String, block: () -> T): T {
        Trace.beginSection(name)
        val t0 = System.nanoTime()
        try {
            return block()
        } finally {
            record(name, (System.nanoTime() - t0) / 1e6)
            Trace.endSection()
        }
    }

    fun record(name: String, ms: Double) { last[name] = ms }

    fun clear() = last.clear()

    fun csvHeader(): String = NAMES.joinToString(",") { "${it}_ms" }

    fun csvRow(): String = NAMES.joinToString(",") { n -> last[n]?.let { "%.2f".format(Locale.US, it) } ?: "" }
}
