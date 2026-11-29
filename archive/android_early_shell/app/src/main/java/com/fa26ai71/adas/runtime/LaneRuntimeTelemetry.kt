package com.fa26ai71.adas.runtime

import java.util.Locale
import kotlin.math.ceil

data class LaneRuntimeSummary(
    val startTimestampNs: Long?,
    val endTimestampNs: Long,
    val durationSeconds: Double,
    val successCount: Int,
    val failureCount: Int,
    val p50PreprocessMs: Double?,
    val p50InferenceMs: Double?,
    val p50PostprocessMs: Double?,
    val p50TotalMs: Double?,
    val p95TotalMs: Double?,
    val outputRateHz: Double,
    val lastLaneCount: Int?,
    val failureReasons: List<String>,
) {
    fun toJson(): String = String.format(
        Locale.US,
        "{\"schema\":\"a73-lane-runtime-telemetry-v1\",\"start_timestamp_ns\":%s," +
            "\"end_timestamp_ns\":%d,\"duration_seconds\":%.6f,\"success_count\":%d," +
            "\"failure_count\":%d,\"p50_preprocess_ms\":%s,\"p50_inference_ms\":%s," +
            "\"p50_postprocess_ms\":%s,\"p50_total_ms\":%s,\"p95_total_ms\":%s," +
            "\"output_rate_hz\":%.6f,\"last_lane_count\":%s,\"failure_reasons\":%s}",
        startTimestampNs?.toString() ?: "null",
        endTimestampNs,
        durationSeconds,
        successCount,
        failureCount,
        number(p50PreprocessMs),
        number(p50InferenceMs),
        number(p50PostprocessMs),
        number(p50TotalMs),
        number(p95TotalMs),
        outputRateHz,
        lastLaneCount?.toString() ?: "null",
        failureReasons.joinToString(prefix = "[", postfix = "]") { "\"${escape(it)}\"" },
    )

    private fun number(value: Double?): String = value?.let { String.format(Locale.US, "%.6f", it) } ?: "null"

    private fun escape(value: String): String = value.replace("\\", "\\\\").replace("\"", "\\\"")
}

class LaneRuntimeTelemetry {
    private var startTimestampNs: Long? = null
    private var lastTimestampNs: Long? = null
    private var successCount = 0
    private var failureCount = 0
    private var lastLaneCount: Int? = null
    private val preprocessMs = mutableListOf<Double>()
    private val inferenceMs = mutableListOf<Double>()
    private val postprocessMs = mutableListOf<Double>()
    private val totalMs = mutableListOf<Double>()
    private val failureReasons = linkedSetOf<String>()

    @Synchronized
    fun recordSuccess(
        timestampNs: Long,
        preprocess: Double,
        inference: Double,
        postprocess: Double,
        laneCount: Int,
    ) {
        recordTimestamp(timestampNs)
        require(listOf(preprocess, inference, postprocess).all { it.isFinite() && it >= 0.0 })
        require(laneCount >= 0)
        successCount += 1
        lastLaneCount = laneCount
        preprocessMs += preprocess
        inferenceMs += inference
        postprocessMs += postprocess
        totalMs += preprocess + inference + postprocess
    }

    @Synchronized
    fun recordFailure(timestampNs: Long, reason: String) {
        recordTimestamp(timestampNs)
        require(reason.isNotBlank())
        failureCount += 1
        failureReasons += reason
    }

    @Synchronized
    fun summary(nowNs: Long): LaneRuntimeSummary {
        require(nowNs >= 0L)
        val start = startTimestampNs
        val duration = if (start == null || nowNs <= start) 0.0 else (nowNs - start) / 1_000_000_000.0
        return LaneRuntimeSummary(
            start,
            nowNs,
            duration,
            successCount,
            failureCount,
            percentile(preprocessMs, 0.50),
            percentile(inferenceMs, 0.50),
            percentile(postprocessMs, 0.50),
            percentile(totalMs, 0.50),
            percentile(totalMs, 0.95),
            if (duration > 0.0) successCount / duration else 0.0,
            lastLaneCount,
            failureReasons.toList(),
        )
    }

    private fun recordTimestamp(timestampNs: Long) {
        require(timestampNs >= 0L)
        lastTimestampNs?.let { require(timestampNs >= it) { "timestamps must be monotonic" } }
        if (startTimestampNs == null) startTimestampNs = timestampNs
        lastTimestampNs = timestampNs
    }

    private fun percentile(values: List<Double>, fraction: Double): Double? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        val index = (ceil(fraction * sorted.size).toInt() - 1).coerceIn(sorted.indices)
        return sorted[index]
    }
}
