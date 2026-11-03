package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject

/**
 * Stream-to-PC video GPS: emit CSV rows as `sensor.gps` samples when the frame's
 * [videoMs] passes each row's `video_ms`, using the frame clock for `t_ns`.
 * Never mixes live LocationManager / IMU (callers must pass an empty imu list).
 */
object StreamVideoGps {
    data class EmitResult(val nextIndex: Int, val gps: JSONArray)

    /**
     * Advance [nextIndex] through [samples] sorted by video_ms; every row with
     * `videoMs <= videoMs` becomes one GPS object stamped with [tNs].
     */
    fun dueGps(
        samples: List<GpsSpeedSample>,
        nextIndex: Int,
        videoMs: Long,
        tNs: Long,
    ): EmitResult {
        var i = nextIndex.coerceAtLeast(0)
        val arr = JSONArray()
        while (i < samples.size && samples[i].videoMs <= videoMs.toDouble()) {
            val s = samples[i]
            val obj = JSONObject()
                .put("t_ns", tNs)
                .put("speed_mps", s.speedMps)
            if (s.speedAccMps != null) {
                obj.put("speed_acc_mps", s.speedAccMps)
            } else {
                obj.put("speed_acc_mps", JSONObject.NULL)
            }
            arr.put(obj)
            i++
        }
        return EmitResult(i, arr)
    }

    /** Bottom-status fragment: `GPS: csv (n rows) | live | none`. */
    fun statusLabel(sourceIsVideo: Boolean, csvRowCount: Int): String = when {
        sourceIsVideo && csvRowCount > 0 -> "GPS: csv ($csvRowCount rows)"
        sourceIsVideo -> "GPS: none"
        else -> "GPS: live"
    }
}
