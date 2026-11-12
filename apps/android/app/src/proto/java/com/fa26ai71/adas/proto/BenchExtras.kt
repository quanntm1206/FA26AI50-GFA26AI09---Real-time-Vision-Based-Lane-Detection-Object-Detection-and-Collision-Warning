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
    /** E5 phone bench: `yolov8s_int8_320` (deployed) | `yolo11n_tflite_544x960`. */
    val detModel: String = DET_DEFAULT,
    /** LiteRT accelerator for the TFLite detector: `cpu` | `gpu`. */
    val detBackend: String = "cpu",
    /** `clrnet800` (deployed 800x320) | `clrnet640` (E5 L-a 640x256) | `clrnet640_int8` | `clrnet640_split_gpu`. */
    val laneModel: String = LANE_DEFAULT,
    /** E5 phone FPS variant `<H>x<W>_<fp16|int8>` (phone_fps_protocol_v1); empty = the part-P 544x960 fp16 file. */
    val detVariant: String = "",
    /** GpuDelegate options: `default` (part P) | `tuned` (precision loss allowed, sustained speed, serialization cache). */
    val gpuOpts: String = "default",
    /** CLRNet ORT session threads (LaneVariants.THREADS), phone_lane_fps_protocol_v1. */
    val laneThreads: String = "default",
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
            .put("det_model", detModel)
            .put("det_backend", detBackend)
            .put("lane_model", laneModel)
            .put("det_variant", detVariant)
            .put("gpu_opts", gpuOpts)
            .put("lane_threads", laneThreads)
            .put("max_boxes", maxBoxes ?: org.json.JSONObject.NULL)

    companion object {
        const val DET_DEFAULT = "yolov8s_int8_320"
        const val DET_E5 = "yolo11n_tflite_544x960"
        /** AdasProto app (interactive + headless stream) detector; the E5 bench keeps DET_DEFAULT for its frozen protocol. */
        const val DET_APP_DEFAULT = DET_E5
        const val LANE_DEFAULT = "clrnet800"
        const val LANE_E5 = "clrnet640"
        val LANE_EXTRA = setOf("clrnet640_int8", "clrnet640_split_gpu", "clrnet800_gs", "clrnet800_split_gs", "clrnet640_split_gs",
            "ufldv2s800_spike_gpu", "ufldv2s800_spike_h512_gpu", "ufldv2s800_gpu", "clrnet800_rfs", "ufldv2s800_gpu_fp32", "ufldv2s800_htp")
        private val VARIANT_RE = Regex("[0-9]{3}x[0-9]{3}_(fp16|int8)(_dd)?")   // _dd = E5 run D-d (BDD + A73 fold A)

        fun parse(
            confRaw: String?,
            resizeRaw: String?,
            ufldDecodeRaw: String?,
            dumpLogitsRaw: String?,
            precisionRaw: String?,
            lanePrecisionRaw: String? = null,
            detModelRaw: String? = null,
            detBackendRaw: String? = null,
            laneModelRaw: String? = null,
            detVariantRaw: String? = null,
            gpuOptsRaw: String? = null,
            laneThreadsRaw: String? = null,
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
            val detModel = pick(detModelRaw, DET_DEFAULT, setOf(DET_DEFAULT, DET_E5), "det_model")
            val detBackend = pick(detBackendRaw, "cpu", setOf("cpu", "gpu"), "det_backend")
            // phone_lane_fps_protocol_v1 variants (LaneVariants.ALL) besides the two E5 bench names
            val laneModel = pick(laneModelRaw, LANE_DEFAULT, setOf(LANE_DEFAULT, LANE_E5) + LANE_EXTRA, "lane_model")
            require(!(laneModel != LANE_DEFAULT && lanePrecision == "int8")) { "lane_precision=int8 is clrnet800 only; use lane_model=clrnet640_int8" }
            val detVariant = detVariantRaw?.trim().orEmpty()
            require(detVariant.isEmpty() || VARIANT_RE.matches(detVariant)) { "bad det_variant: $detVariant" }
            require(detVariant.isEmpty() || detModel == DET_E5) { "det_variant needs det_model=$DET_E5" }
            val gpuOpts = pick(gpuOptsRaw, "default", setOf("default", "tuned"), "gpu_opts")
            return BenchExtras(
                conf = conf,
                resize = BenchResizeMode.fromWire(resizeRaw),
                ufldDecode = UfldDecodeMode.fromWire(ufldDecodeRaw),
                dumpLogits = dump,
                precision = precision,
                lanePrecision = lanePrecision,
                detModel = detModel,
                detBackend = detBackend,
                laneModel = laneModel,
                detVariant = detVariant,
                gpuOpts = gpuOpts,
                laneThreads = pick(laneThreadsRaw, "default", LaneVariants.THREADS, "lane_threads"),
            )
        }

        private fun pick(raw: String?, default: String, allowed: Set<String>, name: String): String {
            val v = raw?.trim()?.ifEmpty { null } ?: default
            require(v in allowed) { "unknown $name: $v" }
            return v
        }
    }
}
