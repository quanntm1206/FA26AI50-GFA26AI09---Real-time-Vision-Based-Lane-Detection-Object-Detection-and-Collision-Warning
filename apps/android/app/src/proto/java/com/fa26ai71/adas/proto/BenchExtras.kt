package com.fa26ai71.adas.proto

import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.UfldDecodeMode

/**
 * Optional bench intent extras. Defaults preserve today's behaviour.
 */
data class BenchExtras(
    val conf: Float = 0.30f,
    val resize: BenchResizeMode = BenchResizeMode.ANDROID,
    val ufldDecode: UfldDecodeMode = UfldDecodeMode.Full,
    val dumpLogits: Boolean = false,
    val precision: String = "int8",
    val lanePrecision: String = "fp32",
) {
    val maxBoxes: Int? get() = if (conf < 0.30f) 300 else null

    fun toHeaderJson(): org.json.JSONObject =
        org.json.JSONObject()
            .put("conf", conf.toDouble())
            .put("resize", when (resize) {
                BenchResizeMode.ANDROID -> "android"
                BenchResizeMode.CV2 -> "cv2"
            })
            .put("ufld_decode", UfldDecodeMode.toWire(ufldDecode))
            .put("dump_logits", if (dumpLogits) 1 else 0)
            .put("precision", precision)
            .put("lane_precision", lanePrecision)
            .put("max_boxes", maxBoxes ?: org.json.JSONObject.NULL)

    companion object {
        fun parse(
            confRaw: String?,
            resizeRaw: String?,
            ufldDecodeRaw: String?,
            dumpLogitsRaw: String?,
            precisionRaw: String?,
            lanePrecisionRaw: String? = null,
        ): BenchExtras {
            val conf = confRaw?.trim()?.takeIf { it.isNotEmpty() }?.toFloatOrNull()
                ?: 0.30f
            val dump = when (dumpLogitsRaw?.trim()) {
                null, "", "0", "false", "False" -> false
                "1", "true", "True" -> true
                else -> dumpLogitsRaw.toIntOrNull() == 1
            }
            val precision = precisionRaw?.trim()?.ifEmpty { null } ?: "int8"
            val lanePrecision = when (val raw = lanePrecisionRaw?.trim()?.ifEmpty { null } ?: "fp32") {
                "fp32", "int8" -> raw
                else -> throw IllegalArgumentException("unknown lane_precision: $raw")
            }
            return BenchExtras(
                conf = conf,
                resize = BenchResizeMode.fromWire(resizeRaw),
                ufldDecode = UfldDecodeMode.fromWire(ufldDecodeRaw),
                dumpLogits = dump,
                precision = precision,
                lanePrecision = lanePrecision,
            )
        }
    }
}
