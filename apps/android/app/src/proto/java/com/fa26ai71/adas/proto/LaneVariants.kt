package com.fa26ai71.adas.proto

import android.content.res.AssetManager
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.marking.LaneRuntime
import java.io.File

/** Lane model variants of phone_lane_fps_protocol_v1 (asset + network input size), shared by ProtoActivity and BenchRunner. */
/** App default lane threads: clrnet800 fp32 xnnpack4 = 282 vs 423 ms on A73, parity 1.0 (phone_lane_gs_v3.md). */
const val LANE_THREADS_DEFAULT = "xnnpack4"

/**
 * Prototype branch proto/depth-lane-rfs-20261110 only: lane model used by ProtoActivity when no lane_model extra is given.
 * clrnet800_rfs = lane_curve_protocol_v1 C2 (curve repeat-factor sampling), passed V1/V2 on VAL; app-path VAL F1 0.8106 vs
 * 0.8054 base, curve 0.6829 vs 0.6420 (docs/reports/lane/lane_curve_v1.md on lane/exp-ufld-student-gpu). Phone G1 not yet run.
 * BenchExtras.LANE_DEFAULT (bench runs) stays clrnet800.
 */
const val PROTO_LANE_DEFAULT = "clrnet800_rfs"

object LaneVariants {
    /** [studentGrid] > 0: asset is a row-anchor student TFLite (UfldV2GpuLaneRuntime) with that many grid cells. */
    /** [qnn]: asset is a QNN QDQ ONNX of the student (studentGrid > 0) run on the Hexagon HTP (QnnLaneRuntime, adastest flavor). */
    class Variant(val asset: ModelAsset, val inputW: Int, val inputH: Int, val bnTflite: ModelAsset? = null, val studentGrid: Int = 0, val fp32: Boolean = false,
                  val qnn: Boolean = false)

    val ALL = mapOf(
        "clrnet800" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18.onnx", "a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4", "clrnet-r18"),
            800, 320,
        ),
        // same architecture / IO as clrnet800; weights = clrnet_rfs_seed29 14.pth (sha f13c87b8...), export_quan_lane_onnx.py
        "clrnet800_rfs" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18-rfs-s29.onnx", "0885f6e3384ff6d9b48675baee8b462085edfdf17e7d4984f022ee88ad343ab4", "clrnet-r18-rfs-s29"),
            800, 320,
        ),
        "clrnet800_int8" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18.int8.backbone_neck.onnx", "260e5e9b799cb4d7750aa8f32abca5f6536e0e1721dd66afaf77ad0238dab203", "clrnet-r18-int8"),
            800, 320,
        ),
        "clrnet640" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18-e5-640x256.onnx", "3822a9bb6e6cabac428284ac58366ce3bebd55946b91bf3c0c08798b74f6f198", "clrnet-r18-e5-640x256"),
            640, 256,
        ),
        "clrnet640_int8" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18-e5-640x256.int8.backbone_neck.onnx", "ad5c1e5d0dfda958878ac739604e77f16100c24a82d9f1cb1557f866bf7cd2bf", "clrnet-r18-e5-640x256-int8"),
            640, 256,
        ),
        // asset = ORT head (fp32), bnTflite = backbone+neck fp16 on the GPU delegate (scripts/phone/clrnet_split.py)
        "clrnet640_split_gpu" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18-e5-640x256.head.onnx", "3c0891ec0b520a495e3146f91ff0951bd6f66c5026873b7a221a04354eb83016", "clrnet-r18-e5-640x256-head"),
            640, 256,
            ModelAsset("clrnet_bn", "models/clrnet-r18-e5-640x256.bn_fp16.tflite", "5547cd7e12d170e35f02272a6945c49f2215952bfc053fc623787e581d54ecd1", "clrnet-r18-e5-640x256-bn-fp16"),
        ),
        // GridSample rewritten as exact 4-tap Gather bilinear (scripts/phone/clrnet_gridsample_rewrite.py, max err ~5e-6)
        "clrnet800_gs" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18.gs.onnx", "b5561ae77408ffddd7cc00406c167045590440e705375613bb139e7ffe490e04", "clrnet-r18-gs"),
            800, 320,
        ),
        "clrnet800_split_gs" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18.head.gs.onnx", "acb93d2dae228c955a7d151bf714da2749bffe9f203ef85dab28e2f921bd9d42", "clrnet-r18-head-gs"),
            800, 320,
            ModelAsset("clrnet_bn", "models/clrnet-r18.bn_fp16.tflite", "a8bec858e4d54ab53d8fbf56785665dda8030d4fb80f07ec62360b881aea1be6", "clrnet-r18-bn-fp16"),
        ),
        // B0 spike (random init, scripts/lane/b0_spike_export.py): GPU delegate coverage + latency only, lanes meaningless
        "ufldv2s800_spike_gpu" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_spike_float16.tflite", "86e92096312b7e6c9c3d94b0a51065dced61cbe4fc7503a1adb80920c1842730", "ufldv2s800-spike-h2048"),
            800, 320, studentGrid = 100,
        ),
        "ufldv2s800_spike_h512_gpu" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_spike_h512_float16.tflite", "1cb25164ef6c9380681bbeab99f673b6f9f360a318d62a8cdad3546b32648588", "ufldv2s800-spike-h512"),
            800, 320, studentGrid = 100,
        ),
        // trained student (phone_lane_ufld_student_protocol_v1): stage2 distill w 0.25, seed 43 ep20 (best VAL full 0.7686 of 3 seeds),
        // scripts/export_lane_student_tflite.py, fp16 onnx2tf; fp16 vs torch loc argmax agreement 0.9993 on 5 VAL images
        "ufldv2s800_gpu" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_student_float16.tflite", "3cfe458aa2770e537d9043c2617fb402e82254397a7a40008fad829e3666d2b4", "ufldv2s800-student-s43"),
            800, 320, studentGrid = 100,
        ),
        // same file, GPU delegate with precision loss off (fp32 compute): app_fps_protocol_v1 lane G1 check of the fp16 deviation
        "ufldv2s800_gpu_fp32" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_student_float16.tflite", "3cfe458aa2770e537d9043c2617fb402e82254397a7a40008fad829e3666d2b4", "ufldv2s800-student-s43"),
            800, 320, studentGrid = 100, fp32 = true,
        ),
        // same student (ONNX of seed 43 ep20) as QNN QDQ u16 activations / u8 per-channel weights, calibration 300 CULane train
        // images seed 17 (scripts/phone/export_student_qdq.py --act u16 --per-channel); HTP G1 tolerant 0.950 on PC-made inputs,
        // HTP p50 18.8 ms (app_fps_protocol_v1 amendment 1c)
        "ufldv2s800_htp" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_student_qdq_u16_pc.onnx", "9028e7c522316cbd58f6c064d02c88a198a736ce3201028c1cccb0244a7a5c5b", "ufldv2s800-student-s43-qdq-u16pc"),
            800, 320, studentGrid = 100, qnn = true,
        ),
        // amendment 12 D1: the same student fine-tuned on A73 CLRNet-R18 pseudo-labels (6142 pool frames, session 130656 excluded) +
        // CULane, seed 17 ep08, same QDQ recipe; offline PASS_conditional (amendment_12c), phone ABBA only
        "ufldv2s800_a12d1_htp" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_student_a12d1_qdq_u16_pc.onnx", "c1d4e1fb6119832c7e2bd53a7597d6318206801276c0ce8b759ba13a271c855c", "ufldv2s800-student-a12d1-qdq-u16pc"),
            800, 320, studentGrid = 100, qnn = true,
        ),
        // amendment 13 D2: D1 recipe with ignore-aware pseudo-labels (R1 uncertain lanes, R2 empty ego slot below 10 m/s, R3 rows below
        // a short ego lane) + CULane ratio 2, seed 17 ep08, same QDQ recipe; offline PASS on every gate and selected over D3 / D1H
        // (G3 0.9201), phone ABBA only
        "ufldv2s800_a13d2_htp" to Variant(
            ModelAsset("lane_student", "models/ufldv2s800_student_a13d2_qdq_u16_pc.onnx", "71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301", "ufldv2s800-student-a13d2-qdq-u16pc"),
            800, 320, studentGrid = 100, qnn = true,
        ),
        "clrnet640_split_gs" to Variant(
            ModelAsset("clrnet", "models/clrnet-r18-e5-640x256.head.gs.onnx", "cb2efd4a3186acd40901d0bc60326c8cc97c6d50024fff5e1c5caba9b6a15c5f", "clrnet-r18-e5-640x256-head-gs"),
            640, 256,
            ModelAsset("clrnet_bn", "models/clrnet-r18-e5-640x256.bn_fp16.tflite", "5547cd7e12d170e35f02272a6945c49f2215952bfc053fc623787e581d54ecd1", "clrnet-r18-e5-640x256-bn-fp16"),
        ),
    )
    /** Execution backend of a lane runtime for the logs (gpu / xnnpack4 / htp / ort_cpu_fallback), null for the ORT CLRNet runtimes. */
    fun backendOf(rt: LaneRuntime?): String? = (rt as? UfldV2GpuLaneRuntime)?.backend ?: (rt as? QnnLaneRuntime)?.backend

    val THREADS = setOf("default", "1", "2", "3", "4", "xnnpack1", "xnnpack2", "xnnpack3", "xnnpack4", "nnapi", "nnapi_fp16")
    val CLRNET_CUTS = (0..2).map { "/neck/fpn_convs.$it/conv/Conv_output_0" }

    /**
     * Opens [name]; `default` threads with spinning on = OnnxSessionFactory (the app's existing opener).
     * Returns null (with [onFail] called) when the session cannot be opened.
     */
    fun open(
        assets: AssetManager,
        filesDir: File,
        name: String,
        threads: String = "default",
        spin: Boolean = true,
        onFail: (String) -> Unit = {},
        nativeLibDir: String = "",
    ): LaneRuntime? {
        val v = ALL.getValue(name)
        val modelDir = File(filesDir, "models")
        if (v.qnn) {
            val f = when (val m = ProtoOrt.materialize(assets, v.asset, modelDir, "onnx")) {
                is ProtoOrt.Materialized.Ok -> m.file
                is ProtoOrt.Materialized.Failed -> { onFail("${m.unavailable.reasonCode} ${m.unavailable.detail}"); return null }
            }
            return QnnLaneRuntime(f, v.inputW, v.inputH, v.studentGrid, nativeLibDir)
        }
        if (v.studentGrid > 0) {
            val f = when (val m = ProtoOrt.materialize(assets, v.asset, modelDir, "tflite")) {
                is ProtoOrt.Materialized.Ok -> m.file
                is ProtoOrt.Materialized.Failed -> { onFail("${m.unavailable.reasonCode} ${m.unavailable.detail}"); return null }
            }
            return UfldV2GpuLaneRuntime(f, v.inputW, v.inputH, v.studentGrid, File(filesDir, "gpu_cache"), precisionLossAllowed = !v.fp32)
        }
        val r = if (v.bnTflite != null || threads != "default" || !spin) {
            ProtoOrt.openLane(assets, v.asset, modelDir, threads, spin)
        } else {
            OnnxSessionFactory.open(assets, v.asset, modelDir)
        }
        val session = when (r) {
            is ModelSessionOpenResult.Ready -> r.session
            is ModelSessionOpenResult.Unavailable -> { onFail("${r.reasonCode} ${r.detail}"); return null }
        }
        val bn = v.bnTflite ?: return ClrnetLaneRuntime(session, inputW = v.inputW, inputH = v.inputH)
        val bnFile = when (val m = ProtoOrt.materialize(assets, bn, modelDir, "tflite")) {
            is ProtoOrt.Materialized.Ok -> m.file
            is ProtoOrt.Materialized.Failed -> { onFail("bn ${m.unavailable.reasonCode} ${m.unavailable.detail}"); session.close(); return null }
        }
        return ClrnetLaneRuntime(SplitClrnetBackend(bnFile, session, CLRNET_CUTS, File(filesDir, "gpu_cache")), v.inputW, v.inputH)
    }
}
