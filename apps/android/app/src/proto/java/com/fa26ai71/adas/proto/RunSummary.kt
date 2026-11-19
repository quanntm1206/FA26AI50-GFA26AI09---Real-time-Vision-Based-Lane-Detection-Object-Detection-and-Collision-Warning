package com.fa26ai71.adas.proto

import org.json.JSONObject

/**
 * summary.json of one run (app_test_protocol_v1), from the run's metrics.csv and thermal.csv. Times are relative to the first
 * metrics row (same System.nanoTime clock as thermal.csv). Percentiles interpolate linearly (numpy default).
 * fps_5_20min = frames with 300 s <= t < 1200 s / (min(1200, t_last) - 300); null for runs shorter than 5 min.
 */
object RunSummary {
    private val SEVERE_OR_WORSE = setOf("SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN")
    private val MODERATE_OR_WORSE = SEVERE_OR_WORSE + "MODERATE"

    private fun table(csv: String): List<Map<String, String>> {
        val lines = csv.lineSequence().filter { it.isNotBlank() }.toList()
        if (lines.isEmpty()) return emptyList()
        val head = lines.first().split(",")
        return lines.drop(1).map { l -> val v = l.split(","); head.indices.associate { head[it] to v.getOrElse(it) { "" } } }
    }

    fun percentile(sorted: List<Double>, q: Double): Double? {
        if (sorted.isEmpty()) return null
        val pos = q * (sorted.size - 1)
        val lo = pos.toInt()
        val hi = minOf(lo + 1, sorted.size - 1)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
    }

    private fun stats(xs: List<Double>): JSONObject {
        val s = xs.sorted()
        return JSONObject().put("n", s.size).put("p50", percentile(s, 0.5) ?: JSONObject.NULL)
            .put("p95", percentile(s, 0.95) ?: JSONObject.NULL).put("mean", if (s.isEmpty()) JSONObject.NULL else s.average())
    }

    private fun opt(x: Double?): Any = x ?: JSONObject.NULL

    fun summarize(metricsCsv: String, thermalCsv: String, laneBackend: String?, detectorBackend: String?): JSONObject {
        val m = table(metricsCsv)
        val th = table(thermalCsv)
        val tNs = m.mapNotNull { it["t_ns"]?.toLongOrNull() }
        val t0 = tNs.firstOrNull() ?: th.firstOrNull()?.get("t_ns")?.toLongOrNull() ?: 0L
        val ts = tNs.map { (it - t0) / 1e9 }
        val tLast = ts.lastOrNull()
        val fpsWin = if (tLast == null || tLast <= 300.0) null else {
            ts.count { it >= 300.0 && it < 1200.0 } / (minOf(1200.0, tLast) - 300.0)
        }
        val fpsAll = if (ts.size >= 2 && tLast!! > ts.first()) (ts.size - 1) / (tLast - ts.first()) else null
        fun col(name: String) = m.mapNotNull { it[name]?.toDoubleOrNull() }
        val thT = th.map { ((it["t_ns"]?.toLongOrNull() ?: t0) - t0) / 1e9 }
        fun firstAt(states: Set<String>) = th.indexOfFirst { it["thermal_status"] in states }.takeIf { it >= 0 }?.let { thT[it] }
        val lvl = th.mapNotNull { it["battery_level"]?.toDoubleOrNull() }
        val batRate = if (lvl.size >= 2 && thT.last() > thT.first()) (lvl.first() - lvl.last()) / ((thT.last() - thT.first()) / 60.0) else null
        val temps = th.mapNotNull { it["battery_temp_c"]?.toDoubleOrNull() }
        return JSONObject()
            .put("frames", m.size)
            .put("duration_s", opt(tLast))
            .put("fps_5_20min", opt(fpsWin))
            .put("fps_all", opt(fpsAll))
            .put("det_ms", stats(col("det_ms")))
            .put("lane_ms", stats(col("lane_ms").filter { it > 0.0 }))
            .put("total_ms", stats(col("total_ms")))
            .put("ego_lane_frac", if (m.isEmpty()) JSONObject.NULL else
                m.count { !it["margin_left_m"].isNullOrEmpty() && !it["margin_right_m"].isNullOrEmpty() }.toDouble() / m.size)
            .put("lane_events", m.sumOf { r -> r["lane_event"].orEmpty().split("|").count { it.isNotBlank() } })
            .put("t_moderate_s", opt(firstAt(MODERATE_OR_WORSE)))
            .put("t_severe_s", opt(firstAt(SEVERE_OR_WORSE)))
            .put("battery_pct_per_min", opt(batRate))
            .put("battery_temp_start_c", opt(temps.firstOrNull()))
            .put("battery_temp_max_c", opt(temps.maxOrNull()))
            .put("lane_backend", laneBackend ?: JSONObject.NULL)
            .put("detector_backend", detectorBackend ?: JSONObject.NULL)
    }
}
