package com.fa26ai71.adas.proto

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log
import com.fa26ai71.adas.BuildConfig
import com.fa26ai71.adas.inference.DeploymentModelManifest
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import com.fa26ai71.adas.inference.UfldDecodeMode
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.marking.LaneRuntime
import com.fa26ai71.adas.marking.MarkingRuntime
import com.fa26ai71.adas.teach.CropSpec
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

// E5 phone students (bench only; files copied into assets by scripts/phone/push_bench.ps1, never committed)
private const val E5_DET_ASSET = "models/yolo11n_e5_544x960_float16.tflite"
private const val E5_DET_SHA256 = "a476d2fb7f3d2dfd4122b42ab7cc14390bcc876facdff3660857e2d07928eae1"
private const val E5_LANE_ASSET = "models/clrnet-r18-e5-640x256.onnx"
private const val E5_LANE_SHA256 = "3822a9bb6e6cabac428284ac58366ce3bebd55946b91bf3c0c08798b74f6f198"

/**
 * Headless batch runner: same models/sessions/thresholds as the live proto pipeline
 * unless optional [BenchExtras] select conf / resize / ufld_decode / dump_logits / vtype.
 */
class BenchRunner(
    private val context: Context,
    private val extras: BenchExtras = BenchExtras(),
    private val onProgress: (index: Int, total: Int, module: String, thermal: Int) -> Unit = { _, _, _, _ -> },
) {
    private val tag = "AdasBench"
    private val powerManager = context.getSystemService(PowerManager::class.java)
    private val modelDir = File(context.filesDir, "models")
    private val precision: String get() = extras.precision

    private var yolo: ObjectDetector? = null
    private var detBackendUsed: String? = null
    private var ufld: UfldLaneRuntime? = null
    private var clrnet: LaneRuntime? = null
    private var sizePrior: RangeSizePrior? = null
    private var vtClassifier: VehicleTypeClassifier? = null
    private var vtManifestText: String? = null
    private var markingRuntime: MarkingRuntime? = null
    private var laneEventEngine: LaneEventEngine? = null
    private var laneEventsProduceCount = 0L
    private var lastBenchMarking: com.fa26ai71.adas.marking.MarkingFrame? = null
    private val openSessions = ArrayList<InferenceSession>()
    private var intraOpThreads = 2
    private val loadedModels = JSONArray()
    private val cropTopFraction = 0.17

    fun run(setName: String) {
        val benchRoot = File(context.filesDir, "bench/$setName")
        val manifestFile = File(benchRoot, "manifest.json")
        require(manifestFile.isFile) { "missing manifest: ${manifestFile.absolutePath}" }
        val manifest = BenchManifest.parse(manifestFile.readText())
        require(manifest.set == setName) {
            "manifest set=${manifest.set} does not match --es set=$setName"
        }
        val baseOut = if (precision == "int8") "bench_out/$setName" else "bench_out/${setName}_$precision"
        val laneOut = if (extras.lanePrecision == "int8") "${baseOut}_laneint8" else baseOut
        // E5 models get their own output dir; the deployed defaults keep the old names
        val e5Tag = listOfNotNull(
            if (extras.detModel != BenchExtras.DET_DEFAULT) {
                listOf(extras.detModel, extras.detVariant.ifEmpty { null }, extras.detBackend,
                    if (extras.gpuOpts != "default") extras.gpuOpts else null).filterNotNull().joinToString("_")
            } else null,
            if (extras.laneModel != BenchExtras.LANE_DEFAULT) extras.laneModel else null,
        ).joinToString("_")
        val outDirName = if (e5Tag.isEmpty()) laneOut else "${laneOut}_$e5Tag"
        val outDir = File(context.filesDir, outDirName)
        outDir.mkdirs()
        File(outDir, "DONE").delete()
        BenchResultWriter.writeProgress(outDir, 0, manifest.items.size)

        val startMs = System.currentTimeMillis()
        openModels()
        // ONE pipeline state across lane_events items (CLRNet → marking every 3rd → LaneEvents).
        laneEventsProduceCount = 0L
        lastBenchMarking = null
        laneEventEngine = manifest.cameraProfile?.let { LaneEventEngine(it) }
        laneEventEngine?.reset()
        val itemsOut = JSONArray()
        var ok = 0
        var err = 0

        try {
            for ((i, item) in manifest.items.withIndex()) {
                val idx = i + 1
                val total = manifest.items.size
                onProgress(idx, total, item.tasks.firstOrNull()?.wire ?: "?", currentThermalStatus())
                val pausedS = BenchThermalGuard.awaitBelowSevere(::currentThermalStatus)
                val row = runItem(benchRoot, outDir, item, pausedS, manifest) { module ->
                    onProgress(idx, total, module, currentThermalStatus())
                }
                if (row.has("error") && !row.isNull("error")) err++ else ok++
                itemsOut.put(row)
                BenchResultWriter.writeProgress(outDir, idx, total)
            }
        } finally {
            closeModels()
            laneEventEngine = null
            lastBenchMarking = null
        }

        val endMs = System.currentTimeMillis()
        val header = JSONObject()
            .put("device_model", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("android_sdk", Build.VERSION.SDK_INT)
            .put("app_version", BuildConfig.VERSION_NAME)
            .put("models", loadedModels)
            .put("ort_version", ortVersion())
            .put("intra_op_threads", intraOpThreads)
            .put("detector_precision", precision)
            .put("lane_precision", extras.lanePrecision)
            .put("det_backend_used", detBackendUsed ?: "ort_cpu")
            .put("extras", extras.toHeaderJson())
            .put("start_time_ms", startMs)
            .put("end_time_ms", endMs)
            .put("item_count", manifest.items.size)
            .put("ok_count", ok)
            .put("error_count", err)
        vtManifestText?.let { text ->
            header.put(
                "vehicle_type_manifest",
                JSONObject()
                    .put("asset", VehicleTypeManifest.ASSET_PATH)
                    .put("sha256", sha256OfString(text))
                    .put("raw", JSONObject(text)),
            )
        }
        val doc = BenchResultWriter.buildDocument(setName, header, itemsOut)
        BenchResultWriter.writeResults(outDir, doc)
        BenchResultWriter.writeDoneMarker(outDir)
        Log.i(tag, "bench done set=$setName ok=$ok err=$err out=${outDir.absolutePath}")
    }

    private fun runItem(
        benchRoot: File,
        outDir: File,
        item: BenchItem,
        pausedS: Double,
        manifest: BenchManifest,
        onModule: (String) -> Unit,
    ): JSONObject {
        val row = JSONObject()
            .put("id", item.id)
            .put("file", item.file)
            .put("tasks", JSONArray(item.tasks.map { it.wire }))
            .put("timestamp_ms", System.currentTimeMillis())
            .put("thermal_status", currentThermalStatus())
            .put("battery_temp_c", batteryTempC())
            .put("paused_s", pausedS)
        item.tMs?.let { row.put("t_ms", it) }
        try {
            val needsBitmap = item.tasks.any { it != BenchTask.RANGE }
            val bitmap = if (needsBitmap) {
                decodeStill(File(benchRoot, item.file))
            } else {
                null
            }
            try {
                for (task in item.tasks) {
                    onModule(task.wire)
                    when (task) {
                        BenchTask.OBJECT -> row.put("object", runObject(bitmap!!))
                        BenchTask.LANE_CLRNET -> row.put("lane_clrnet", runClrnet(bitmap!!))
                        BenchTask.LANE_UFLD -> row.put("lane_ufld", runUfld(bitmap!!, outDir, item.id))
                        BenchTask.RANGE -> row.put("range", runRange(item))
                        BenchTask.VTYPE -> row.put("vtype", runVtype(bitmap!!, item))
                        BenchTask.LANE_EVENTS -> row.put(
                            "lane_events",
                            runLaneEvents(bitmap!!, item, manifest.cameraProfile!!),
                        )
                    }
                }
            } finally {
                bitmap?.recycle()
            }
        } catch (t: Throwable) {
            Log.w(tag, "item ${item.id} failed: ${t.message}", t)
            row.put("error", t.message ?: t.javaClass.simpleName)
        }
        return row
    }

    private fun runObject(bitmap: Bitmap): JSONObject {
        val det = yolo ?: error("YOLO not loaded")
        val t0 = System.nanoTime()
        val result = det.detect(
            bitmap,
            confThresh = extras.conf,
            maxBoxes = extras.maxBoxes,
            resizeMode = extras.resize,
        )
        val totalMs = (System.nanoTime() - t0) / 1e6
        val boxes = JSONArray()
        for (b in result.boxes) {
            boxes.put(
                JSONObject()
                    .put("cls", b.className)
                    .put("score", b.score.toDouble())
                    .put("x1", b.x1.toDouble())
                    .put("y1", b.y1.toDouble())
                    .put("x2", b.x2.toDouble())
                    .put("y2", b.y2.toDouble()),
            )
        }
        return JSONObject()
            .put("boxes", boxes)
            .put("infer_ms", result.inferMs)
            .put("total_ms", totalMs)
    }

    private fun runClrnet(bitmap: Bitmap): JSONObject {
        val runtime = clrnet ?: error("CLRNet not loaded")
        val rect = Rect(0, 0, bitmap.width, bitmap.height)
        val t0 = System.nanoTime()
        val lanes = runtime.run(bitmap, rect, extras.resize)
        val totalMs = (System.nanoTime() - t0) / 1e6
        val o = JSONObject()
            .put("lanes", lanesToJson(lanes.map { ln -> ln.map { p -> p.x.toDouble() to p.y.toDouble() } }))
            .put("infer_ms", runtime.lastInferMs)
            .put("total_ms", totalMs)
        if (LaneVariants.ALL[extras.laneModel]?.bnTflite != null) {
            SplitClrnetBackend.last?.let { o.put("bn_gpu_ms", it.bnMs).put("head_ms", it.headMs).put("copy_ms", it.copyMs) }
        }
        // student: the backend actually used (gpu, or xnnpack4 when the GPU delegate could not be created)
        LaneVariants.backendOf(runtime)?.let { o.put("lane_backend", it) }
        return o
    }

    /**
     * Ordered bench task: CLRNet (app crop) → marking every 3rd item → LaneEventEngine.
     * State is held on the runner across items.
     */
    private fun runLaneEvents(bitmap: Bitmap, item: BenchItem, profile: CameraProfile): JSONObject {
        val runtime = clrnet ?: error("CLRNet not loaded")
        val mkRt = markingRuntime ?: error("MarkingRuntime not loaded")
        val eng = laneEventEngine ?: error("LaneEventEngine not ready")
        eng.setProfile(profile)

        val crop = CropSpec(bitmap.width, bitmap.height, cropTopFraction)
        val rect = Rect(0, crop.top, bitmap.width, crop.bottom)
        val tLane0 = System.nanoTime()
        val lanesPt = runtime.run(bitmap, rect, extras.resize)
        val laneMs = (System.nanoTime() - tLane0) / 1e6
        laneEventsProduceCount++

        var markMs = 0.0
        if ((laneEventsProduceCount - 1L) % 3L == 0L) {
            val argb = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(argb, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            val mk = mkRt.process(argb, bitmap.width, bitmap.height, lanesPt)
            lastBenchMarking = mk
            markMs = mk.ms
        } else {
            markMs = lastBenchMarking?.ms ?: 0.0
        }
        val mk = lastBenchMarking
        val tNs = (item.tMs ?: 0L) * 1_000_000L
        val le = eng.update(
            tNs = tNs,
            lanes = lanesPt,
            imageW = bitmap.width,
            imageH = bitmap.height,
            markingLeft = mk?.left?.voted,
            markingRight = mk?.right?.voted,
        )

        fun sideJson(side: com.fa26ai71.adas.marking.SideResult?): JSONObject {
            if (side == null) return JSONObject()
            fun dec(d: com.fa26ai71.adas.marking.MarkDecision?) = JSONObject()
                .put("type", d?.type)
                .put("multiplicity", d?.multiplicity)
                .put("color", d?.color)
                .put("reason", d?.reason)
            return JSONObject()
                .put("frame", dec(side.frame))
                .put("voted", dec(side.voted))
        }

        val events = JSONArray()
        for (ev in le.events) {
            events.put(
                JSONObject()
                    .put("kind", ev.kind)
                    .put("t_ns", ev.tNs)
                    .put("side", ev.side)
                    .put("severity", ev.severity)
                    .put("track_id", ev.trackId)
                    .put("emitted_ns", ev.emittedNs),
            )
        }
        fun fitJson(f: BoundaryFit?) = if (f == null) JSONObject.NULL else JSONObject()
            .put("y_at_5m", f.yAt5m)
            .put("slope", f.slope)
            .put("n_points", f.nPoints)

        return JSONObject()
            .put("t_ms", item.tMs)
            .put("lanes", lanesToJson(lanesPt.map { ln -> ln.map { p -> p.x to p.y } }))
            .put("marking_left", sideJson(mk?.left))
            .put("marking_right", sideJson(mk?.right))
            .put("margin_left_m", le.marginLeftM ?: JSONObject.NULL)
            .put("margin_right_m", le.marginRightM ?: JSONObject.NULL)
            .put("raw_state", le.rawState ?: JSONObject.NULL)
            .put("held_state", le.heldState ?: JSONObject.NULL)
            .put("left_fit", fitJson(le.leftFit))
            .put("right_fit", fitJson(le.rightFit))
            .put("events", events)
            .put("lane_ms", laneMs)
            .put("mark_ms", markMs)
            .put("lane_events_ms", le.ms)
            .put("clrnet_infer_ms", runtime.lastInferMs)
    }

    private fun runUfld(bitmap: Bitmap, outDir: File, itemId: String): JSONObject {
        val runtime = ufld ?: error("UFLD not loaded")
        val rect = Rect(0, 0, bitmap.width, bitmap.height)
        val t0 = System.nanoTime()
        val result = runtime.run(
            bitmap, rect, 0,
            resizeMode = extras.resize,
            decodeMode = extras.ufldDecode,
            dumpLogits = extras.dumpLogits,
        )
        val totalMs = (System.nanoTime() - t0) / 1e6
        val obj = JSONObject()
            .put("lanes", lanesToJson(result.lanes.map { ln -> ln.map { p -> p.x to p.y } }))
            .put("infer_ms", result.inferenceMs)
            .put("total_ms", totalMs)
            .put("ufld_decode", UfldDecodeMode.toWire(extras.ufldDecode))
        if (extras.dumpLogits) {
            val logits = result.logits ?: error("dump_logits requested but logits null")
            val input = result.inputTensor ?: error("dump_logits requested but input null")
            val logitsDir = File(outDir, "logits").also { it.mkdirs() }
            val bin = File(logitsDir, "$itemId.bin")
            writeFloat32Le(bin, logits)
            obj.put("logits_file", "logits/$itemId.bin")
            obj.put("ufld_input_sha256", sha256OfFloats(input))
        }
        return obj
    }

    private fun runRange(item: BenchItem): JSONObject {
        val prior = sizePrior ?: error("size prior not loaded")
        val fy = item.fy ?: error("fy required")
        val estimates = JSONArray()
        for (box in item.rangeBoxes) {
            val h = box.y2 - box.y1
            val est = prior.estimate(box.cls, h, fy)
            estimates.put(
                JSONObject()
                    .put("cls", box.cls)
                    .put("x1", box.x1)
                    .put("y1", box.y1)
                    .put("x2", box.x2)
                    .put("y2", box.y2)
                    .put("range_m", if (est != null) est.rangeM else JSONObject.NULL)
                    .put("sigma_m", if (est != null) est.sigmaM else JSONObject.NULL),
            )
        }
        return JSONObject().put("estimates", estimates)
    }

    private fun runVtype(bitmap: Bitmap, item: BenchItem): JSONObject {
        val clf = vtClassifier ?: error("vehicle type classifier not loaded")
        val prior = sizePrior ?: error("size prior not loaded")
        val results = JSONArray()
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        for (box in item.vtBoxes) {
            val crop = VehicleTypeCropV1.marginCrop(
                bitmap.width, bitmap.height, box.x1, box.y1, box.x2, box.y2,
            )
            val accepted = crop != null
            val entry = JSONObject()
                .put("cls", box.cls)
                .put("x1", box.x1)
                .put("y1", box.y1)
                .put("x2", box.x2)
                .put("y2", box.y2)
                .put("crop_accepted", accepted)
            if (!accepted) {
                entry.put("top1", JSONObject.NULL)
                    .put("top1_conf", JSONObject.NULL)
                    .put("probs", JSONObject.NULL)
                    .put("decide", JSONObject.NULL)
                    .put("range_m", JSONObject.NULL)
                    .put("infer_ms", JSONObject.NULL)
                results.put(entry)
                continue
            }
            val nchw = VehicleTypeCropV1.preprocessArgb(
                pixels, bitmap.width, bitmap.height, box.x1, box.y1, box.x2, box.y2, clf.imgsz,
            )
            if (nchw == null) {
                entry.put("crop_accepted", false)
                results.put(entry)
                continue
            }
            val t0 = System.nanoTime()
            val (decision, probs) = clf.classifyNchw(box.cls, box.y2 - box.y1, nchw)
            val inferMs = (System.nanoTime() - t0) / 1e6
            entry.put("infer_ms", inferMs)
            if (probs != null) {
                entry.put("top1", probs.top1)
                entry.put("top1_conf", probs.top1Conf.toDouble())
                val pObj = JSONObject()
                for (i in probs.classes.indices) {
                    pObj.put(probs.classes[i], probs.probs[i].toDouble())
                }
                entry.put("probs", pObj)
            } else {
                entry.put("top1", JSONObject.NULL).put("top1_conf", JSONObject.NULL).put("probs", JSONObject.NULL)
            }
            if (decision != null) {
                entry.put(
                    "decide",
                    JSONObject()
                        .put("label", decision.label)
                        .put("confidence", decision.confidence)
                        .put("model_id", decision.modelId),
                )
            } else {
                entry.put("decide", JSONObject.NULL)
            }
            if (item.fy != null && item.fy > 0.0) {
                val typePair = decision?.let { it.label to it.confidence }
                val est = prior.estimateWithType(
                    className = box.cls,
                    boxHeightPx = box.y2 - box.y1,
                    fy = item.fy,
                    vehicleType = typePair,
                    boxX1 = box.x1,
                    boxY1 = box.y1,
                    boxX2 = box.x2,
                    boxY2 = box.y2,
                    imageW = bitmap.width,
                    imageH = bitmap.height,
                )
                entry.put("range_m", if (est != null) est.rangeM else JSONObject.NULL)
                entry.put("sigma_m", if (est != null) est.sigmaM else JSONObject.NULL)
            } else {
                entry.put("range_m", JSONObject.NULL)
                entry.put("sigma_m", JSONObject.NULL)
            }
            results.put(entry)
        }
        return JSONObject().put("boxes", results)
    }

    private fun lanesToJson(lanes: List<List<Pair<Double, Double>>>): JSONArray {
        val out = JSONArray()
        for (lane in lanes) {
            val pts = JSONArray()
            for ((x, y) in lane) {
                pts.put(JSONArray().put(x).put(y))
            }
            out.put(pts)
        }
        return out
    }

    private fun decodeStill(file: File): Bitmap {
        require(file.isFile) { "image missing: ${file.absolutePath}" }
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        return BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: error("BitmapFactory.decodeFile failed: ${file.absolutePath}")
    }

    private fun openModels() {
        val assets = context.assets
        val manifestText = assets.open("models/phone_models_manifest.json").bufferedReader().use { it.readText() }
        val root = JSONObject(manifestText)
        val namesArr = root.getJSONArray("class_names")
        val classNames = (0 until namesArr.length()).map { namesArr.getString(it) }
        if (extras.detModel == BenchExtras.DET_E5) {
            openE5Detector(classNames)
        } else {
            openDeployedDetector(manifestText, classNames)
        }
        openLaneAndRest()
    }

    private fun openE5Detector(classNames: List<String>) {
        val asset = if (extras.detVariant.isEmpty()) {
            ModelAsset("yolo", E5_DET_ASSET, E5_DET_SHA256, "yolo11n-e5")
        } else {
            TfliteYoloDetector.variantAsset(TfliteYoloDetector.readVariants(context), extras.detVariant)
        }
        val file = when (val m = ProtoOrt.materialize(context.assets, asset, modelDir, "tflite")) {
            is ProtoOrt.Materialized.Ok -> m.file
            is ProtoOrt.Materialized.Failed -> error("YOLO E5: ${m.unavailable.reasonCode} ${m.unavailable.detail}")
        }
        val det = TfliteYoloDetector(
            file, classNames, useGpu = extras.detBackend == "gpu",
            gpuTuned = extras.gpuOpts == "tuned", gpuCacheDir = File(context.filesDir, "gpu_cache"),
        )
        yolo = det
        detBackendUsed = det.backend
        loadedModels.put(BenchResultWriter.modelEntry("yolo", asset.assetPath, asset.expectedSha256 ?: ""))
    }

    private fun openDeployedDetector(manifestText: String, classNames: List<String>) {
        val assets = context.assets
        val selected = PhoneModelsManifest.selectDetector(manifestText, imgsz = 320, precision = precision)
        val yoloAsset = ModelAsset("yolo", selected.assetPath, selected.sha256, "yolov8s")
        var openMeta: ProtoOrt.OpenMeta? = null
        when (
            val r = ProtoOrt.openCpu(
                assets, yoloAsset, modelDir,
                intraOpThreads = 2,
                metaOut = { openMeta = it },
            )
        ) {
            is ModelSessionOpenResult.Ready -> {
                intraOpThreads = openMeta?.intraOpThreads ?: 2
                openSessions.add(r.session)
                yolo = YoloDetector(r.session, classNames, 320)
                loadedModels.put(
                    BenchResultWriter.modelEntry("yolo", selected.assetPath, selected.sha256),
                )
            }
            is ModelSessionOpenResult.Unavailable ->
                error("YOLO: ${r.reasonCode} ${r.detail}")
        }
    }

    private fun openLaneAndRest() {
        val assets = context.assets

        val laneManifest = assets.open("models/models_manifest.json").bufferedReader().use { it.readText() }
        val laneAsset = DeploymentModelManifest.decodeStrict(
            laneManifest, requiredIds = setOf("lane"), allowedIds = setOf("detector", "lane"),
        ).first { it.id == "lane" }
        when (val lr = OnnxSessionFactory.open(assets, laneAsset, modelDir)) {
            is ModelSessionOpenResult.Ready -> {
                openSessions.add(lr.session)
                ufld = UfldLaneRuntime(lr.session)
                loadedModels.put(
                    BenchResultWriter.modelEntry(
                        "lane_ufld",
                        laneAsset.assetPath,
                        laneAsset.expectedSha256 ?: "",
                    ),
                )
            }
            is ModelSessionOpenResult.Unavailable ->
                Log.w(tag, "UFLD unavailable ${lr.reasonCode} ${lr.detail}")
        }

        // phone_lane_fps_protocol_v1: new variants, or any variant with a non-default thread config
        val laneVariantName = when {
            extras.laneModel == BenchExtras.LANE_DEFAULT && extras.lanePrecision == "int8" -> "clrnet800_int8"
            else -> extras.laneModel
        }
        val viaVariants = extras.laneModel in BenchExtras.LANE_EXTRA || extras.laneThreads != "default"
        if (viaVariants) {
            val v = LaneVariants.ALL.getValue(laneVariantName)
            clrnet = LaneVariants.open(assets, modelDir.parentFile!!, laneVariantName, extras.laneThreads,
                onFail = { Log.w(tag, "CLRNet unavailable $it") }, nativeLibDir = context.applicationInfo.nativeLibraryDir)
            loadedModels.put(BenchResultWriter.modelEntry("lane_clrnet", v.asset.assetPath, v.asset.expectedSha256 ?: ""))
            v.bnTflite?.let { loadedModels.put(BenchResultWriter.modelEntry("lane_clrnet_bn", it.assetPath, it.expectedSha256 ?: "")) }
        }
        val clrAsset = if (viaVariants) {
            null
        } else if (extras.laneModel == BenchExtras.LANE_E5) {
            ModelAsset("clrnet", E5_LANE_ASSET, E5_LANE_SHA256, "clrnet-r18-e5-640x256")
        } else if (extras.lanePrecision == "int8") {
            ModelAsset(
                "clrnet",
                "models/clrnet-r18.int8.backbone_neck.onnx",
                "260e5e9b799cb4d7750aa8f32abca5f6536e0e1721dd66afaf77ad0238dab203",
                "clrnet-r18-int8",
            )
        } else {
            ModelAsset(
                "clrnet",
                "models/clrnet-r18.onnx",
                "a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4",
                "clrnet-r18",
            )
        }
        if (clrAsset != null) when (val cr = OnnxSessionFactory.open(assets, clrAsset, modelDir)) {
            is ModelSessionOpenResult.Ready -> {
                openSessions.add(cr.session)
                clrnet = if (extras.laneModel == BenchExtras.LANE_E5) {
                    ClrnetLaneRuntime(cr.session, inputW = 640, inputH = 256)
                } else {
                    ClrnetLaneRuntime(cr.session)
                }
                loadedModels.put(
                    BenchResultWriter.modelEntry(
                        "lane_clrnet",
                        clrAsset.assetPath,
                        clrAsset.expectedSha256 ?: "",
                    ),
                )
            }
            is ModelSessionOpenResult.Unavailable ->
                Log.w(tag, "CLRNet unavailable ${cr.reasonCode} ${cr.detail}")
        }

        val markAsset = ModelAsset(
            "marking",
            AdasPipeline.MARKING_ASSET,
            AdasPipeline.MARKING_SHA256,
            "c16-ensemble",
        )
        when (val mr = OnnxSessionFactory.open(assets, markAsset, modelDir)) {
            is ModelSessionOpenResult.Ready -> {
                openSessions.add(mr.session)
                markingRuntime = MarkingRuntime(mr.session)
                loadedModels.put(
                    BenchResultWriter.modelEntry("marking", markAsset.assetPath, AdasPipeline.MARKING_SHA256),
                )
            }
            is ModelSessionOpenResult.Unavailable ->
                Log.w(tag, "Marking unavailable ${mr.reasonCode} ${mr.detail}")
        }

        val priorText = assets.open("size_prior_v1.json").bufferedReader().use { it.readText() }
        sizePrior = RangeSizePrior.fromJson(priorText)
        loadedModels.put(
            BenchResultWriter.modelEntry(
                "size_prior",
                "size_prior_v1.json",
                sha256OfString(priorText),
            ),
        )

        vtManifestText = try {
            assets.open(VehicleTypeManifest.ASSET_PATH).bufferedReader().use { it.readText() }
        } catch (_: Exception) {
            null
        }
        vtClassifier = VehicleTypeClassifier.tryOpen(assets, modelDir)
        vtClassifier?.manifest?.heads?.forEach { (head, spec) ->
            loadedModels.put(
                BenchResultWriter.modelEntry("vt_$head", "models/${spec.file}", spec.sha256),
            )
        }
    }

    private fun closeModels() {
        (yolo as? AutoCloseable)?.let { runCatching { it.close() } }
        yolo = null
        ufld = null
        clrnet = null
        sizePrior = null
        markingRuntime = null
        runCatching { vtClassifier?.close() }
        vtClassifier = null
        for (s in openSessions.asReversed()) {
            try {
                s.close()
            } catch (_: Throwable) {
            }
        }
        openSessions.clear()
    }

    private fun currentThermalStatus(): Int {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return powerManager?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
        }
        return PowerManager.THERMAL_STATUS_NONE
    }

    private fun batteryTempC(): Float {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val temp = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 250) ?: 250
        return temp / 10f
    }

    private fun ortVersion(): String {
        return try {
            val env = OrtEnvironment.getEnvironment()
            env.javaClass.methods.firstOrNull { it.name == "getVersion" && it.parameterCount == 0 }
                ?.invoke(env)?.toString()
                ?: env.javaClass.fields.firstOrNull { it.name.equals("version", ignoreCase = true) }
                    ?.get(null)?.toString()
                ?: "unknown"
        } catch (_: Throwable) {
            "unknown"
        }
    }

    private fun sha256OfString(text: String): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val bytes = digest.digest(text.toByteArray(Charsets.UTF_8))
        return bytes.joinToString("") { "%02x".format(it) }
    }

    private fun sha256OfFloats(floats: FloatArray): String {
        val buf = ByteBuffer.allocate(floats.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (f in floats) buf.putFloat(f)
        val digest = MessageDigest.getInstance("SHA-256").digest(buf.array())
        return digest.joinToString("") { "%02x".format(it) }
    }

    private fun writeFloat32Le(file: File, floats: FloatArray) {
        val buf = ByteBuffer.allocate(floats.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (f in floats) buf.putFloat(f)
        file.writeBytes(buf.array())
    }
}
