package com.fa26ai71.adas

import android.Manifest
import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.BatteryManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.provider.MediaStore
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.fa26ai71.adas.inference.DeploymentModelManifest
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.marking.MarkingFrame
import com.fa26ai71.adas.marking.MarkingRuntime
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.teach.CropSpec
import com.fa26ai71.adas.teach.CrossingDetector
import com.fa26ai71.adas.teach.EgoSelector
import com.fa26ai71.adas.teach.FrameAssessment
import com.fa26ai71.adas.teach.LaneOverlayView
import com.fa26ai71.adas.teach.LaneState
import com.fa26ai71.adas.teach.Pt
import com.fa26ai71.adas.teach.SessionRecorder
import com.fa26ai71.adas.teach.CameraInfoDump
import com.fa26ai71.adas.teach.ImuLogger
import com.fa26ai71.adas.teach.StorageTarget
import com.fa26ai71.adas.teach.TeachAccumulator
import com.fa26ai71.adas.teach.TeachPose
import com.fa26ai71.adas.teach.TeachProfile
import com.fa26ai71.adas.teach.TiltReader
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import org.json.JSONObject

/**
 * LaneTeach: research recorder + teach-based lane-crossing warning (simulator-validated method, NOT a safety system).
 * Teach poses are recorded with the car stationary; warnings are experimental and must not be relied upon while driving.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var overlay: LaneOverlayView
    private lateinit var banner: TextView
    private lateinit var status: TextView
    private lateinit var recordButton: Button
    private lateinit var executor: ExecutorService
    private lateinit var tilt: TiltReader
    private var tone: ToneGenerator? = null

    @Volatile private var runtime: UfldLaneRuntime? = null
    @Volatile private var markingRt: MarkingRuntime? = null
    @Volatile private var clrnet: ClrnetLaneRuntime? = null
    @Volatile private var lastMarking: MarkingFrame? = null
    @Volatile private var modelReason: String = "đang nạp model…"
    private var videoCapture: VideoCapture<Recorder>? = null
    private var camera: androidx.camera.core.Camera? = null
    private var previewUc: Preview? = null
    private var analysisUc: ImageAnalysis? = null
    @Volatile private var modelOn = true
    @Volatile private var analysisBound = true                       // false in record-only mode: Preview + Video only (FHD)
    private val offRowTask = object : Runnable {                     // record-only: 2 Hz tilt/speed row + status refresh
        override fun run() {
            if (!analysisBound) {
                val now = SystemClock.elapsedRealtimeNanos()
                session?.frame(listOf(now, "", frameIndex, "", 0, "MODEL_OFF", "", "",
                    tilt.pitchDeg?.let { "%.2f".format(Locale.US, it) } ?: "", tilt.rollDeg?.let { "%.2f".format(Locale.US, it) } ?: "",
                    speedMps?.let { "%.2f".format(Locale.US, it) } ?: "", videoStartElapsedMs?.let { (now / 1_000_000L - it).toString() } ?: "",
                    pendingEvent.also { pendingEvent = null } ?: "", "\"\"").joinToString(","))
                status.text = statusLine("CHỈ GHI (model tắt, video FHD)")
            }
            ui.postDelayed(this, 500)
        }
    }
    @Volatile private var minPeriodNs = MIN_PERIOD_NS               // raised to HOT_PERIOD_NS while the phone is hot
    private var splitMs = SPLIT_MS                    // test override: am start --el split_ms <ms>
    private val ui = Handler(Looper.getMainLooper())
    private var restartPending = false
    private var imuLogger: ImuLogger? = null
    private lateinit var modelButton: Button
    @Volatile private var healthText = ""
    private val splitTask = Runnable { if (session != null) { restartPending = true; stopRecording(auto = true) } }
    private val healthTask = object : Runnable { override fun run() { healthTick(); ui.postDelayed(this, HEALTH_MS) } }
    private var recording: Recording? = null
    @Volatile private var session: SessionRecorder? = null
    @Volatile private var videoStartElapsedMs: Long? = null

    @Volatile private var cropTop = 0.17
    @Volatile private var profile: TeachProfile? = null
    @Volatile private var detector: CrossingDetector? = null
    private var draftLeftTouch: List<Double?>? = null
    private var draftCenter: Pair<List<Double?>, List<Double?>>? = null
    private var draftRightTouch: List<Double?>? = null
    private var draftTilt: Pair<Double?, Double?> = null to null
    @Volatile private var teachingPose: TeachPose? = null
    private var teachAcc: TeachAccumulator? = null                      // analysis thread only
    @Volatile private var teachUntilNs = 0L

    @Volatile private var speedMps: Double? = null
    private var frameIndex = 0L
    private var lastInferNs = 0L
    @Volatile private var lastInferMs = 0.0
    @Volatile private var lastState: LaneState = LaneState.UNTAUGHT
    @Volatile private var pendingEvent: String? = null
    private var rotationWarned = false

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        if (result[Manifest.permission.CAMERA] == true) startCamera() else banner("Cần quyền camera", Color.GRAY)
        if (result[Manifest.permission.ACCESS_FINE_LOCATION] == true) startGps()
    }

    @Volatile private var lastFix: Location? = null
    private var storage: StorageTarget = StorageTarget.PRIMARY
    private lateinit var storageButton: Button
    private val locationListener = LocationListener { loc: Location ->
        speedMps = if (loc.hasSpeed()) loc.speed.toDouble() else null
        lastFix = loc
        session?.gps(gpsRow(loc))
    }

    private fun gpsRow(loc: Location): String {
        fun f(ok: Boolean, v: Double, fmt: String) = if (ok) fmt.format(Locale.US, v) else ""
        val ns = loc.elapsedRealtimeNanos
        return listOf(
            ns, loc.time, "%.7f".format(Locale.US, loc.latitude), "%.7f".format(Locale.US, loc.longitude),
            f(loc.hasAltitude(), loc.altitude, "%.1f"), f(loc.hasAccuracy(), loc.accuracy.toDouble(), "%.1f"),
            f(loc.hasSpeed(), loc.speed.toDouble(), "%.2f"), f(loc.hasSpeedAccuracy(), loc.speedAccuracyMetersPerSecond.toDouble(), "%.2f"),
            f(loc.hasBearing(), loc.bearing.toDouble(), "%.1f"), f(loc.hasBearingAccuracy(), loc.bearingAccuracyDegrees.toDouble(), "%.1f"),
            videoStartElapsedMs?.let { (ns / 1_000_000L - it).toString() } ?: "",
        ).joinToString(",")
    }

    private fun gpsStatus(): String {
        val fix = lastFix ?: return "GPS: chưa có fix"
        val ageS = (SystemClock.elapsedRealtimeNanos() - fix.elapsedRealtimeNanos) / 1e9
        val acc = if (fix.hasAccuracy()) "±%.0f m".format(fix.accuracy) else "±?"
        return if (ageS > 5) "GPS: MẤT fix %.0f s".format(ageS) else "GPS $acc"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.preview_view)
        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER
        overlay = findViewById(R.id.overlay)
        banner = findViewById(R.id.banner)
        status = findViewById(R.id.status)
        recordButton = findViewById(R.id.btn_record)
        executor = Executors.newSingleThreadExecutor()
        tilt = TiltReader(this)
        tone = runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 100) }.getOrNull()

        val prefs = getSharedPreferences("laneteach", MODE_PRIVATE)
        cropTop = prefs.getFloat("crop_top", 0.17f).toDouble()
        loadProfile()

        findViewById<Button>(R.id.btn_teach_left).setOnClickListener { startTeach(TeachPose.LEFT_TOUCH) }
        findViewById<Button>(R.id.btn_teach_center).setOnClickListener { startTeach(TeachPose.CENTER) }
        findViewById<Button>(R.id.btn_teach_right).setOnClickListener { startTeach(TeachPose.RIGHT_TOUCH) }
        findViewById<Button>(R.id.btn_crop_up).setOnClickListener { moveCrop(-0.02) }
        findViewById<Button>(R.id.btn_crop_down).setOnClickListener { moveCrop(+0.02) }
        recordButton.setOnClickListener { if (recording == null) startRecording() else stopRecording() }
        storageButton = findViewById(R.id.btn_storage)
        storageButton.setOnClickListener { cycleStorage() }
        splitMs = intent.getLongExtra("split_ms", SPLIT_MS).coerceAtLeast(30_000L)
        modelButton = findViewById(R.id.btn_model)
        modelButton.setOnClickListener { toggleModel() }
        modelOn = prefs.getBoolean("model_on", true)
        modelButton.text = if (modelOn) "Model: BẬT" else "Model: TẮT (chỉ ghi)"
        ui.post(offRowTask)
        val saved = prefs.getString("storage_volume", null)
        storage = StorageTarget.available(this).firstOrNull { it.volume == saved } ?: StorageTarget.PRIMARY
        if (saved != null && saved != storage.volume) banner("Không thấy thẻ nhớ đã chọn — lưu vào MÁY", Color.rgb(160, 60, 60))
        updateStorageButton()

        loadModel()
        val needed = mutableListOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO, Manifest.permission.ACCESS_FINE_LOCATION)
        permissions.launch(needed.toTypedArray())
    }

    override fun onResume() { super.onResume(); tilt.start() }
    override fun onPause() { tilt.stop(); super.onPause() }

    override fun onDestroy() {
        stopRecording()
        runCatching { (getSystemService(LOCATION_SERVICE) as LocationManager).removeUpdates(locationListener) }
        executor.shutdownNow()
        tone?.release()
        super.onDestroy()
    }

    // ------------------------------------------------------------------ model
    private fun loadModel() {
        executor.execute {
            try {
                if (BuildConfig.DETECTOR == "clrnet") {
                    val ca = ModelAsset("clrnet", "models/clrnet-r18.onnx", CLRNET_SHA256, "clrnet-r18")
                    when (val r = OnnxSessionFactory.open(assets, ca, File(filesDir, "models"))) {
                        is ModelSessionOpenResult.Ready -> { clrnet = ClrnetLaneRuntime(r.session); modelReason = "CLRNet-R18 sẵn sàng" }
                        is ModelSessionOpenResult.Unavailable -> modelReason = "CLRNet lỗi: ${r.reasonCode}"
                    }
                } else {
                    val manifest = assets.open("models/models_manifest.json").bufferedReader().use { it.readText() }
                    val asset = DeploymentModelManifest.decodeStrict(manifest, requiredIds = setOf("lane"), allowedIds = setOf("detector", "lane"))
                        .first { it.id == "lane" }
                    when (val r = OnnxSessionFactory.open(assets, asset, File(filesDir, "models"))) {
                        is ModelSessionOpenResult.Ready -> { runtime = UfldLaneRuntime(r.session); modelReason = "UFLD-R18 sẵn sàng" }
                        is ModelSessionOpenResult.Unavailable -> modelReason = "model lỗi: ${r.reasonCode}"
                    }
                }
                if (BuildConfig.MARKING) {
                    val ma = ModelAsset("marking", "models/marking_c16_ensemble.onnx", MARKING_SHA256, "c16-ensemble")
                    when (val m = OnnxSessionFactory.open(assets, ma, File(filesDir, "models"))) {
                        is ModelSessionOpenResult.Ready -> { markingRt = MarkingRuntime(m.session); modelReason += " + C16 vạch" }
                        is ModelSessionOpenResult.Unavailable -> modelReason += " | C16 lỗi: ${m.reasonCode}"
                    }
                }
            } catch (e: Throwable) {                         // incl. OutOfMemoryError: keep recording video/GPS without the model
                modelReason = "model lỗi: ${e.javaClass.simpleName}"
            }
        }
    }

    // ------------------------------------------------------------------ camera
    private fun selector(w: Int = 1280, h: Int = 720): ResolutionSelector = ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
        .setResolutionStrategy(ResolutionStrategy(android.util.Size(w, h), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
        .build()

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            // Preview is display only: keep it small so the camera can give the recorder FHD.
            val preview = Preview.Builder().setResolutionSelector(selector(640, 360)).build().also { it.surfaceProvider = previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder().setResolutionSelector(selector())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build().also { it.setAnalyzer(executor, ::analyze) }
            // FHD first, then HD; never silently drop below HD (v0.2 fell back to 720x480).
            val recorder = Recorder.Builder()
                .setQualitySelector(QualitySelector.fromOrderedList(listOf(Quality.FHD, Quality.HD), FallbackStrategy.lowerQualityThan(Quality.HD)))
                .build()
            val video = VideoCapture.Builder(recorder).setVideoStabilizationEnabled(false).build()
            val withAnalysis = modelOn                            // record-only: drop the analysis stream so the recorder can take FHD
            previewUc = preview; analysisUc = if (withAnalysis) analysis else null
            provider.unbindAll()
            try {
                camera = if (withAnalysis) provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis, video)
                         else provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, video)
                analysisBound = withAnalysis
                videoCapture = video
            } catch (e: Exception) {
                provider.unbindAll()
                camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                analysisUc = analysis; analysisBound = true
                videoCapture = null
                runOnUiThread { banner("Máy không hỗ trợ quay video đồng thời — chỉ ghi CSV", Color.DKGRAY) }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    @SuppressLint("MissingPermission")
    private fun startGps() {
        runCatching {
            (getSystemService(LOCATION_SERVICE) as LocationManager)
                .requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 0f, locationListener, mainLooper)
        }
    }

    private fun upright(image: ImageProxy): Bitmap {
        val raw = image.toBitmap()
        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return raw
        val out = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rot.toFloat()) }, true)
        raw.recycle()
        return out
    }

    // ------------------------------------------------------------------ per frame
    private fun analyze(image: ImageProxy) {
        try {
            val now = SystemClock.elapsedRealtimeNanos()
            if (!modelOn) {                                  // record-only mode: light 2 Hz row for tilt/speed, no inference
                if (now - lastInferNs >= 500_000_000L) {
                    lastInferNs = now
                    session?.frame(listOf(now, image.imageInfo.timestamp, frameIndex, "", 0, "MODEL_OFF", "", "",
                        tilt.pitchDeg?.let { "%.2f".format(Locale.US, it) } ?: "", tilt.rollDeg?.let { "%.2f".format(Locale.US, it) } ?: "",
                        speedMps?.let { "%.2f".format(Locale.US, it) } ?: "", videoStartElapsedMs?.let { (now / 1_000_000L - it).toString() } ?: "",
                        pendingEvent.also { pendingEvent = null } ?: "", "\"\"").joinToString(","))
                    runOnUiThread { status.text = statusLine("CHỈ GHI (model tắt)") }
                }
                return
            }
            val rt = runtime
            val clr = clrnet
            if (rt == null && clr == null) return
            if (now - lastInferNs < minPeriodNs) return
            lastInferNs = now
            val bmp = upright(image)
            val crop = CropSpec(bmp.width, bmp.height, cropTop)
            val started = SystemClock.elapsedRealtimeNanos()
            var argb: IntArray? = null
            val lines: List<List<Pt>> = try {
                val rect = Rect(0, crop.top, bmp.width, crop.bottom)
                val l = if (clr != null) clr.run(bmp, rect) else rt!!.run(bmp, rect, 0).lanes.map { ln -> ln.map { Pt(it.x, it.y) } }
                if (markingRt != null) argb = IntArray(bmp.width * bmp.height).also { a -> bmp.getPixels(a, 0, bmp.width, 0, 0, bmp.width, bmp.height) }
                l
            } finally {
                bmp.recycle()
            }
            lastInferMs = (SystemClock.elapsedRealtimeNanos() - started) / 1e6
            frameIndex += 1
            val mk = markingRt?.let { m -> argb?.let { a -> m.process(a, crop.width, crop.height, lines) } }
            lastMarking = mk
            if (mk != null) MarkingRuntime.csvRows(now, videoStartElapsedMs?.let { (now / 1_000_000L - it).toString() } ?: "", mk).forEach { session?.marking(it) }

            teachingPose?.let { pose ->
                val acc = teachAcc ?: TeachAccumulator(pose, crop.referenceRows()).also { teachAcc = it }
                acc.add(EgoSelector.select(lines, crop.referenceRows(), crop.width))
                if (now >= teachUntilNs) { teachAcc = null; finishTeach(pose, acc, crop) }
            }

            val p = profile
            val usable = p != null && p.complete() && p.matches(crop.width, crop.height, cropTop)
            val det = if (usable) detector else null
            val assessment: FrameAssessment = det?.update(lines, tilt.pitchDeg, tilt.rollDeg)
                ?: FrameAssessment(LaneState.UNTAUGHT, null, null, if (p != null && !usable) "khung/ảnh đổi → dạy lại" else null)
            val raw = det?.let { assessment.state } ?: LaneState.UNTAUGHT
            if (raw != lastState) {
                onStateChange(lastState, raw)
                lastState = raw
            }
            session?.frame(listOf(
                now, image.imageInfo.timestamp, frameIndex, "%.1f".format(Locale.US, lastInferMs), lines.size, raw.name,
                assessment.leftProgress?.let { "%.3f".format(Locale.US, it) } ?: "", assessment.rightProgress?.let { "%.3f".format(Locale.US, it) } ?: "",
                tilt.pitchDeg?.let { "%.2f".format(Locale.US, it) } ?: "", tilt.rollDeg?.let { "%.2f".format(Locale.US, it) } ?: "",
                speedMps?.let { "%.2f".format(Locale.US, it) } ?: "",
                videoStartElapsedMs?.let { (now / 1_000_000L - it).toString() } ?: "",
                pendingEvent.also { pendingEvent = null } ?: "",
                "\"" + SessionRecorder.encodeLines(lines) + "\"",
            ).joinToString(","))

            overlay.imageWidth = crop.width; overlay.imageHeight = crop.height
            overlay.lines = lines; overlay.crop = crop; overlay.profile = if (usable) p else null; overlay.marking = mk
            rotationWarned = crop.height > crop.width                    // portrait frame: phone not in landscape
            runOnUiThread { render(assessment, crop) }
        } catch (e: Exception) {
            runOnUiThread { status.text = "lỗi xử lý: ${e.javaClass.simpleName}: ${e.message}" }
        } finally {
            image.close()
        }
    }

    private fun onStateChange(old: LaneState, new: LaneState) {
        pendingEvent = "STATE_${old.name}_TO_${new.name}"
        when (new) {
            LaneState.CROSS_LEFT -> tone?.startTone(ToneGenerator.TONE_PROP_BEEP2, 300)
            LaneState.CROSS_RIGHT -> tone?.startTone(ToneGenerator.TONE_CDMA_HIGH_L, 450)
            else -> Unit
        }
    }

    private fun render(a: FrameAssessment, crop: CropSpec) {
        val (text, color) = when (a.state) {
            LaneState.CROSS_LEFT -> "◀ LẤN VẠCH TRÁI" to Color.rgb(220, 40, 40)
            LaneState.CROSS_RIGHT -> "LẤN VẠCH PHẢI ▶" to Color.rgb(220, 40, 40)
            LaneState.APPROACH_LEFT -> "◀ sát vạch trái" to Color.rgb(230, 150, 20)
            LaneState.APPROACH_RIGHT -> "sát vạch phải ▶" to Color.rgb(230, 150, 20)
            LaneState.OK -> "trong làn" to Color.rgb(30, 140, 70)
            LaneState.NO_LANE -> "không thấy vạch" to Color.DKGRAY
            LaneState.SUSPENDED_TILT -> "tạm tắt: ${a.reason}" to Color.DKGRAY
            LaneState.UNTAUGHT -> (teachHint() + (a.reason?.let { " ($it)" } ?: "")) to Color.DKGRAY
        }
        val mk = lastMarking
        if (mk != null && teachingPose == null) {
            banner("TRÁI: ${MarkingRuntime.label(mk.left.voted)}    PHẢI: ${MarkingRuntime.label(mk.right.voted)}", Color.rgb(30, 30, 30))
        } else if (teachingPose == null) banner(text, color)
        val rec = session?.let { "● REC ${it.id} (${it.rows} dòng, ${it.gpsRows} GPS)" } ?: "không ghi"
        val mkInfo = lastMarking?.let { " | vạch ${"%.0f".format(it.ms)} ms" + (it.reason?.let { r -> " ($r)" } ?: "") } ?: ""
        status.text = "$modelReason | ${"%.0f".format(lastInferMs)} ms/khung | khung top ${"%.2f".format(cropTop)} | " +
            "nghiêng ${tilt.pitchDeg?.let { "%.1f".format(it) } ?: "?"}°/${tilt.rollDeg?.let { "%.1f".format(it) } ?: "?"}° | " +
            "tốc độ ${speedMps?.let { "%.0f km/h".format(it * 3.6) } ?: "?"} | ${gpsStatus()} | $healthText$mkInfo | $rec" +
            (if (rotationWarned) " | ⚠ xoay ngang điện thoại" else "") +
            " | ảnh ${crop.width}x${crop.height}"
        overlay.invalidate()
    }

    private fun teachHint(): String {
        val missing = listOfNotNull(
            if (draftLeftTouch == null && profile?.leftTouch?.any { it != null } != true) "TRÁI" else null,
            if (draftCenter == null && profile?.leftCenter?.any { it != null } != true) "GIỮA" else null,
            if (draftRightTouch == null && profile?.rightTouch?.any { it != null } != true) "PHẢI" else null,
        )
        return if (missing.isEmpty()) "mốc chưa hợp lệ — dạy lại" else "chưa dạy mốc: ${missing.joinToString(", ")}"
    }

    // ------------------------------------------------------------------ teach
    private fun startTeach(pose: TeachPose) {
        if (!analysisBound) { banner("Bật model để dạy mốc", Color.DKGRAY); return }
        teachAcc = null
        teachingPose = pose
        teachUntilNs = SystemClock.elapsedRealtimeNanos() + TEACH_NS
        val what = when (pose) { TeachPose.LEFT_TOUCH -> "bánh TRÁI chạm vạch"; TeachPose.CENTER -> "xe GIỮA làn"; TeachPose.RIGHT_TOUCH -> "bánh PHẢI chạm vạch" }
        banner("Đang dạy: $what — giữ xe ĐỨNG YÊN 3 giây…", Color.rgb(40, 90, 200))
        pendingEvent = "TEACH_START_${pose.name}"
    }

    private fun finishTeach(pose: TeachPose, acc: TeachAccumulator, crop: CropSpec) {
        teachingPose = null
        val r = acc.finish()
        pendingEvent = "TEACH_${pose.name}_${if (r.ok) "OK" else "FAIL"}"
        if (!r.ok) { runOnUiThread { banner("Dạy ${pose.name} thất bại: ${r.reason}", Color.rgb(160, 60, 60)) }; return }
        val n = crop.referenceRows().size
        when (pose) {
            TeachPose.LEFT_TOUCH -> draftLeftTouch = r.columns
            TeachPose.RIGHT_TOUCH -> draftRightTouch = r.columns
            TeachPose.CENTER -> { draftCenter = r.columns.take(n) to r.columns.drop(n); draftTilt = tilt.pitchDeg to tilt.rollDeg }
        }
        val old = profile?.takeIf { it.matches(crop.width, crop.height, cropTop) }
        val p = TeachProfile(
            imageWidth = crop.width, imageHeight = crop.height, cropTopFraction = cropTop, rows = crop.referenceRows(),
            leftTouch = draftLeftTouch ?: old?.leftTouch ?: List(n) { null },
            leftCenter = draftCenter?.first ?: old?.leftCenter ?: List(n) { null },
            rightCenter = draftCenter?.second ?: old?.rightCenter ?: List(n) { null },
            rightTouch = draftRightTouch ?: old?.rightTouch ?: List(n) { null },
            pitchDeg = draftTilt.first ?: old?.pitchDeg, rollDeg = draftTilt.second ?: old?.rollDeg,
            createdUtc = utcNow(),
        )
        profile = p
        detector = if (p.complete()) CrossingDetector(p) else null
        File(filesDir, PROFILE_FILE).writeText(p.toJson())
        runOnUiThread {
            banner("Đã dạy ${pose.name}: ${r.frames} khung, dao động ${"%.1f".format(r.spreadPx ?: 0.0)} px" +
                if (p.complete()) " — ĐỦ MỐC, cảnh báo bật" else " — cần thêm mốc", Color.rgb(30, 120, 160))
        }
    }

    private fun loadProfile() {
        val f = File(filesDir, PROFILE_FILE)
        if (!f.isFile) return
        profile = runCatching { TeachProfile.fromJson(f.readText()) }.getOrNull()
        detector = profile?.takeIf { it.complete() }?.let { CrossingDetector(it) }
    }

    private fun moveCrop(delta: Double) {
        cropTop = (cropTop + delta).coerceIn(0.0, 0.5)
        getSharedPreferences("laneteach", MODE_PRIVATE).edit().putFloat("crop_top", cropTop.toFloat()).apply()
        draftLeftTouch = null; draftCenter = null; draftRightTouch = null
        banner("Khung xử lý: top ${"%.2f".format(cropTop)} — đổi khung thì phải dạy lại mốc", Color.DKGRAY)
    }

    // ------------------------------------------------------------------ recording
    @SuppressLint("MissingPermission")
    private fun startRecording() {
        val target = storage
        val free = StorageTarget.freeBytes(this, target)
        if (free != null && free < MIN_FREE_BYTES) {
            banner("${target.label} chỉ còn ${"%.1f".format(free / 1e9)} GB — dọn bớt hoặc đổi nơi lưu", Color.rgb(160, 60, 60))
            return
        }
        val s = SessionRecorder(this, target)
        s.writeText("session.json", JSONObject()
            .put("schema", "laneteach-session-v1").put("id", s.id).put("created_utc", utcNow())
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}").put("android_sdk", Build.VERSION.SDK_INT)
            .put("app_version", BuildConfig.VERSION_NAME).put("storage_volume", target.volume).put("storage_removable", target.removable).put("crop_top_fraction", cropTop).put("tilt_source", tilt.source)
            .put("model", modelReason).put("video", if (videoCapture != null) "Movies/LaneTeach/LaneTeach_${s.id}.mp4" else JSONObject.NULL)
            .put("note", "research recording; warnings experimental, not a safety system").toString(2))
        profile?.let { s.writeText("teach_profile.json", it.toJson()) }
        s.openAll()
        camera?.let { cam ->
            runCatching {
                s.writeText("camera.json", CameraInfoDump.json(cam.cameraInfo,
                    mapOf("preview" to previewUc?.resolutionInfo, "analysis" to analysisUc?.resolutionInfo), "off"))
            }
        }
        session = s
        imuLogger = ImuLogger(this) { s.imu(it) }.also { it.start() }
        ui.removeCallbacks(splitTask); ui.postDelayed(splitTask, splitMs)
        ui.removeCallbacks(healthTask); ui.post(healthTask)
        videoCapture?.let { vc ->
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "${BuildConfig.APP_DIR}_${s.id}.mp4")
                put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
                put(MediaStore.MediaColumns.RELATIVE_PATH, "Movies/${BuildConfig.APP_DIR}")
            }
            val options = MediaStoreOutputOptions.Builder(contentResolver, MediaStore.Video.Media.getContentUri(target.volume)).setContentValues(values).build()
            val pending = vc.output.prepareRecording(this, options)
            val withAudio = if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) pending.withAudioEnabled() else pending
            recording = withAudio.start(ContextCompat.getMainExecutor(this)) { event ->
                if (event is VideoRecordEvent.Start) {
                    videoStartElapsedMs = SystemClock.elapsedRealtime()
                    tone?.startTone(ToneGenerator.TONE_PROP_BEEP, 150)     // audible sync mark in the MP4 audio track
                    pendingEvent = "VIDEO_START_BEEP"
                }
                if (event is VideoRecordEvent.Finalize) {
                    if (event.hasError()) banner("Lỗi ghi video: ${event.error}", Color.rgb(160, 60, 60))
                    if (restartPending) { restartPending = false; startRecording() }   // auto-split: next session after the MP4 is closed
                }
            }
        }
        recordButton.text = getString(R.string.btn_stop)
        pendingEvent = "SESSION_START"
    }

    private fun cycleStorage() {
        if (session != null) { banner("Đang ghi — dừng ghi rồi mới đổi nơi lưu", Color.DKGRAY); return }
        val all = StorageTarget.available(this)
        if (all.size == 1) { banner("Không thấy thẻ nhớ — kiểm tra thẻ đã gắn (Cài đặt > Bộ nhớ)", Color.DKGRAY); storage = all[0] }
        else storage = all[(all.indexOfFirst { it.volume == storage.volume } + 1) % all.size]
        getSharedPreferences("laneteach", MODE_PRIVATE).edit().putString("storage_volume", storage.volume).apply()
        updateStorageButton()
    }

    private fun updateStorageButton() {
        val free = StorageTarget.freeBytes(this, storage)
        storageButton.text = "Lưu: ${storage.label}" + (free?.let { " (%.0f GB)".format(it / 1e9) } ?: "")
    }

    private fun stopRecording(auto: Boolean = false) {
        if (!auto) restartPending = false
        ui.removeCallbacks(splitTask); ui.removeCallbacks(healthTask)
        imuLogger?.stop(); imuLogger = null
        recording?.stop()
        recording = null
        videoStartElapsedMs = null
        session?.close()
        session?.let { banner(if (auto) "Tự cắt phiên ${it.id} — đang mở phiên mới…" else "Đã lưu phiên ${it.id}: Documents/LaneTeach + Movies/LaneTeach", Color.rgb(30, 120, 160)) }
        session = null
        if (::recordButton.isInitialized) recordButton.text = getString(R.string.btn_record)
        if (::storageButton.isInitialized) updateStorageButton()
    }

    private fun toggleModel() {
        if (!modelOn && !analysisBound && session != null) {          // re-binding would cut the running recording
            banner("Đang ghi ở chế độ FHD — dừng ghi rồi mới bật model", Color.DKGRAY); return
        }
        modelOn = !modelOn
        getSharedPreferences("laneteach", MODE_PRIVATE).edit().putBoolean("model_on", modelOn).apply()
        if (session == null) startCamera()                             // rebind: with / without the analysis stream
        pendingEvent = if (modelOn) "MODEL_ON" else "MODEL_OFF"
        modelButton.text = if (modelOn) "Model: BẬT" else "Model: TẮT (chỉ ghi)"
        banner(if (modelOn) "Model bật lại" else "CHỈ GHI: tắt model, vẫn ghi video/GPS/IMU", Color.DKGRAY)
    }

    private fun statusLine(head: String): String {
        val rec = session?.let { "● REC ${it.id} (${it.rows} dòng, ${it.gpsRows} GPS, ${it.imuRows} IMU)" } ?: "không ghi"
        return "$head | ${gpsStatus()} | $healthText | $rec"
    }

    /** Every HEALTH_MS while recording: battery/thermal/storage row; auto record-only when hot, auto stop when storage runs out. */
    private fun healthTick() {
        val s = session ?: return
        val bi = registerReceiver(null, android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED))
        val pct = bi?.let { it.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) * 100 / maxOf(1, it.getIntExtra(BatteryManager.EXTRA_SCALE, 100)) }
        val tempC = bi?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1000)?.takeIf { it > -1000 }?.let { it / 10.0 }
        val plugged = (bi?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        val currentMa = (getSystemService(BATTERY_SERVICE) as BatteryManager).getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) / 1000
        val thermal = (getSystemService(POWER_SERVICE) as PowerManager).currentThermalStatus
        val free = StorageTarget.freeBytes(this, s.storage)
        val now = SystemClock.elapsedRealtimeNanos()
        s.health(listOf(now, videoStartElapsedMs?.let { (now / 1_000_000L - it).toString() } ?: "", pct ?: "", tempC ?: "", plugged, currentMa,
            thermal, free?.let { "%.2f".format(Locale.US, it / 1e9) } ?: "", "%.1f".format(Locale.US, lastInferMs), modelOn).joinToString(","))
        healthText = "pin ${pct ?: "?"}%${if (plugged) "⚡" else ""} ${tempC?.let { "%.0f°C".format(it) } ?: ""}" +
            (if (thermal >= PowerManager.THERMAL_STATUS_MODERATE) " NÓNG($thermal)" else "")
        val hot = thermal >= PowerManager.THERMAL_STATUS_SEVERE
        if (hot && minPeriodNs != HOT_PERIOD_NS) { minPeriodNs = HOT_PERIOD_NS; pendingEvent = "THERMAL_THROTTLE_ON" }
        if (!hot && minPeriodNs != MIN_PERIOD_NS) { minPeriodNs = MIN_PERIOD_NS; pendingEvent = "THERMAL_THROTTLE_OFF" }
        if (hot) healthText += " (model 1/s)"
        if (thermal >= PowerManager.THERMAL_STATUS_EMERGENCY && modelOn) { toggleModel(); banner("Máy quá nóng — tự tắt model, vẫn ghi video/GPS", Color.rgb(200, 120, 20)) }
        if (free != null && free < STOP_FREE_BYTES) { stopRecording(); banner("Sắp hết bộ nhớ — đã dừng ghi", Color.rgb(160, 60, 60)) }
        else if (pct != null && pct <= 5 && !plugged) { stopRecording(); banner("Pin ≤ 5% — đã dừng ghi để giữ file", Color.rgb(160, 60, 60)) }
    }

    private fun banner(text: String, color: Int) {
        banner.text = text
        banner.setBackgroundColor(color)
    }

    private fun utcNow(): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date())

    private companion object {
        const val PROFILE_FILE = "teach_profile.json"
        const val MIN_PERIOD_NS = 100_000_000L          // at most 10 inferences / s
        const val HOT_PERIOD_NS = 1_000_000_000L        // thermal SEVERE+: 1 inference / s (video/GPS/IMU unaffected)
        const val TEACH_NS = 3_000_000_000L
        const val MIN_FREE_BYTES = 2_000_000_000L         // refuse to start a session with < 2 GB free
        const val STOP_FREE_BYTES = 1_000_000_000L        // stop recording below 1 GB free
        const val SPLIT_MS = 20 * 60 * 1000L              // auto-split sessions every 20 min (driver never touches the phone)
        const val HEALTH_MS = 10_000L
        /** ed_phone_marking_20261003/marking_c16_ensemble.onnx (export_report.json onnx_sha256). */
        /** clrnet_bestval_20260928_r4/clrnet-r18.onnx (export_report.json export.onnx_sha256). */
        const val CLRNET_SHA256 = "a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4"
        const val MARKING_SHA256 = "eecaadc6d4343e3b84df5c5561fce765ed1e12a2de4886235c1b3a994c2999cf"
    }
}
