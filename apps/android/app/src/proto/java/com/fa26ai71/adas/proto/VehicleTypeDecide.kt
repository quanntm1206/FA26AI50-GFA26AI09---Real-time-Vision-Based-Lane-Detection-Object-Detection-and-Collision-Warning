package com.fa26ai71.adas.proto

/**
 * Pure decide() / allowed-labels port of
 * `vehicle_type_infer.decide` / `allowed_labels` (method_fixed, no new parameters).
 */
object VehicleTypeDecide {
    val HEAD_OF = mapOf(
        "car" to "car",
        "truck" to "truck",
    )

    val HEAD_CLASSES = mapOf(
        "car" to listOf("low", "minibus_van", "pickup", "tall"),
        "truck" to listOf("articulated_truck", "pickup", "single_unit_truck", "work_van"),
    )

    /** Labels usable for height-prior blend (geodepth TYPE_LABELS_FOR_CLASS). */
    val TYPE_LABELS_FOR_CLASS = mapOf(
        "car" to setOf("low", "tall", "pickup", "minibus_van"),
        "truck" to setOf("work_van", "heavy_truck"),
    )

    data class Decision(
        val label: String,
        val confidence: Double,
        val modelId: String,
    )

    data class Thresholds(
        val minBoxHeightPx: Double = 48.0,
        val minConfidence: Map<String, Double> = mapOf("car" to 0.7, "truck" to 0.6),
        val outputLabelMap: Map<String, Map<String, String>> = mapOf(
            "truck" to mapOf(
                "single_unit_truck" to "heavy_truck",
                "articulated_truck" to "heavy_truck",
            ),
        ),
    )

    fun decide(
        detectorLabel: String,
        boxH: Double,
        top1: String,
        conf: Double,
        thr: Thresholds,
        modelId: String,
    ): Decision? {
        val head = HEAD_OF[detectorLabel] ?: return null
        val minConf = thr.minConfidence[head] ?: return null
        if (boxH < thr.minBoxHeightPx || conf < minConf) return null
        val classes = HEAD_CLASSES[head] ?: return null
        require(top1 in classes) { "$top1 is not a $head head class" }
        val mapped = thr.outputLabelMap[head]?.get(top1) ?: top1
        return Decision(mapped, kotlin.math.round(conf * 10000.0) / 10000.0, modelId)
    }

    fun allowedLabels(head: String, thr: Thresholds): Set<String> {
        val m = thr.outputLabelMap[head].orEmpty()
        return HEAD_CLASSES[head].orEmpty().map { m[it] ?: it }.toSet()
    }
}
