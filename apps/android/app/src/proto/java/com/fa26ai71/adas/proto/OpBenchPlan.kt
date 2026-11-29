package com.fa26ai71.adas.proto

/**
 * amendment 58 step 6 (level 3) bench plan: pure helpers (no ORT / Android), unit tested in OpBenchPlanTest.
 * The in-app runner is [OpModelBench]; this file holds the variant table, the input-shape rule and the latency statistics.
 */
object OpBenchPlan {
    const val WARMUP_S = 30
    const val RUNS = 3
    const val INFERENCES_PER_RUN = 300
    const val MIN_BATTERY_PCT = 25

    enum class Kind { ORT_RANDOM, TFLITE_DET }

    /** [backend]: `htp` (QNN EP, [strictHtp] = CPU EP fallback disabled first) | `cpu` (ORT CPU EP) | `gpu` (LiteRT GPU delegate, tuned). */
    data class Variant(val name: String, val kind: Kind, val backend: String, val strictHtp: Boolean = false)

    val VARIANTS: Map<String, Variant> = listOf(
        Variant("op_qdq_htp", Kind.ORT_RANDOM, "htp", strictHtp = true),
        Variant("op_fp32_cpu", Kind.ORT_RANDOM, "cpu"),
        Variant("app_lane_htp", Kind.ORT_RANDOM, "htp", strictHtp = true),
        // run.json of a group-T run (week_runs/tier2/T/T_20261004_082052): yolo11n_tflite_544x960, 544x960_fp16_dd, gpu, gpu_opts tuned
        Variant("app_det", Kind.TFLITE_DET, "gpu"),
    ).associateBy { it.name }

    /** Counterbalanced passes over [names]: forward then reversed (ABC CBA), repeated for [passes] > 2 alternating. */
    fun order(names: List<String>, passes: Int = 2): List<List<String>> =
        List(passes) { if (it % 2 == 0) names else names.reversed() }

    /** Dynamic / unknown dimensions (<= 0) are fed as 1. */
    fun resolveShape(shape: LongArray): LongArray = LongArray(shape.size) { if (shape[it] > 0) shape[it] else 1L }

    fun elementCount(shape: LongArray): Int {
        var n = 1L
        for (d in resolveShape(shape)) n *= d
        require(n in 1..Int.MAX_VALUE) { "bad element count $n" }
        return n.toInt()
    }

    /** Charger gate: `BatteryManager.EXTRA_PLUGGED` != 0 means AC / USB / wireless power. */
    fun onCharger(plugged: Int) = plugged != 0

    /** Run may start only on battery, battery >= [MIN_BATTERY_PCT] and thermal status 0. Returns the refusal reason or null. */
    fun startRefusal(plugged: Int, batteryPct: Int, thermalStatus: Int): String? = when {
        onCharger(plugged) -> "on_charger"
        batteryPct < MIN_BATTERY_PCT -> "battery_below_$MIN_BATTERY_PCT"
        thermalStatus != 0 -> "thermal_status_$thermalStatus"
        else -> null
    }

    /** amendment 58c part A: sustained run length bounds (s) for the `op_duration_s` extra; 0 = the normal 3 x 300 plan. */
    const val MAX_DURATION_S = 3600
    const val SAMPLE_EVERY_S = 15

    /** `op_duration_s` extra -> seconds; missing / blank / not a positive integer -> 0 (normal plan), capped at [MAX_DURATION_S]. */
    fun parseDurationS(raw: String?): Int = (raw?.trim()?.toIntOrNull() ?: 0).coerceIn(0, MAX_DURATION_S)

    data class Bin(val index: Int, val n: Int, val p50: Double, val p95: Double)

    /** Latency per [binS]-second bin of the run; an inference belongs to the bin of its start time ([startMs], ms since run start). Empty bins are skipped. */
    fun timeBins(startMs: DoubleArray, latencyMs: DoubleArray, binS: Int = 60): List<Bin> {
        require(startMs.size == latencyMs.size) { "start / latency size mismatch" }
        require(binS > 0)
        val groups = java.util.TreeMap<Int, MutableList<Double>>()
        for (i in startMs.indices) groups.getOrPut((startMs[i] / (binS * 1000.0)).toInt().coerceAtLeast(0)) { mutableListOf() }.add(latencyMs[i])
        return groups.map { (k, v) ->
            val s = stats(v.toDoubleArray())
            Bin(k, s.n, s.p50, s.p95)
        }
    }

    /** Why a sustained run must stop now (null = go on): charger first, then battery below [MIN_BATTERY_PCT]. */
    fun sustainedStop(plugged: Int, batteryPct: Int): String? = when {
        onCharger(plugged) -> "on_charger"
        batteryPct < MIN_BATTERY_PCT -> "battery_below_$MIN_BATTERY_PCT"
        else -> null
    }

    data class Stats(val n: Int, val p50: Double, val p95: Double, val mean: Double, val hz: Double)

    /** Nearest-rank percentile on the sorted values (p in 0..100). */
    fun percentile(sorted: DoubleArray, p: Double): Double {
        require(sorted.isNotEmpty())
        val rank = Math.ceil(p / 100.0 * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }

    fun stats(latencyMs: DoubleArray): Stats {
        require(latencyMs.isNotEmpty())
        val s = latencyMs.sortedArray()
        val mean = latencyMs.average()
        return Stats(s.size, percentile(s, 50.0), percentile(s, 95.0), mean, 1000.0 / mean)
    }
}
