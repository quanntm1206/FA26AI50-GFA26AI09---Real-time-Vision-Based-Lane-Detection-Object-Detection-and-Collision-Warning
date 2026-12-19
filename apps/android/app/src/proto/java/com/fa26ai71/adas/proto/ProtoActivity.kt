package com.fa26ai71.adas.proto

import com.fa26ai71.adas.proto.depth.D5Params
import com.fa26ai71.adas.proto.depth.DepthTtcParams
import com.fa26ai71.adas.proto.depth.DepthTtcStage

import android.Manifest
import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Matrix
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.fa26ai71.adas.R
import com.fa26ai71.adas.inference.DeploymentModelManifest
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.marking.LaneRuntime
import com.fa26ai71.adas.marking.MarkingRuntime
import com.fa26ai71.adas.runtime.ThermalMonitor
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt

class ProtoActivity : ComponentActivity(), SensorEventListener {
    private enum class Mode { HOME, CAMERA, VIDEO, STREAM, PC_STREAM }

    private lateinit var home: ScrollView
    private lateinit var cooling: LinearLayout
    private lateinit var controls: LinearLayout
    private lateinit var preview: PreviewView
    private lateinit var videoView: ImageView
    private lateinit var overlay: ProtoOverlayView
    private lateinit var simBar: SeekBar
    private lateinit var simLabel: TextView
    private lateinit var streamStatus: TextView
    private lateinit var coolingDetail: TextView

    /** Camera / inference — must NOT share loadModels or the guard loop. */
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val loadExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val guardExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val inferBusy = AtomicBoolean(false)
    private val frameId = AtomicLong(0)
    // lane timing log (phone_lane_fps_protocol_v1): which frame the lane result in use was computed on
    private val droppedFrames = AtomicLong(0)
    private val laneExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val laneInFlight = AtomicBoolean(false)
    private var laneSubmittedAt = Int.MIN_VALUE / 2
    private var mode = Mode.HOME
    @Volatile private var pipeline: AdasPipeline? = null
    @Volatile private var modelsReady = false
    @Volatile private var modelsFailedReason: String? = null
    @Volatile private var modelsLoading = true
    private var loadStartedAt = 0L
    private var loggedFrames = 0
    private var yoloSession: AutoCloseable? = null
    private var laneRuntime: UfldLaneRuntime? = null
    private var clrnetRuntime: LaneRuntime? = null
    private var pcReceiver: PcStreamReceiver? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var videoReplay: VideoReplay? = null
    private var streamSender: StreamSender? = null
    private var runLogger: RunLogger? = null
    /** lanes.csv of the run with the vp_x / vp_y columns (amendment 6); null unless lane_log is on in a headless run. */
    private var laneLog: LaneLog? = null
    /** Headless video stream from intent extras (E5 phone FPS, phone_fps_protocol_v1); null = the normal interactive app. */
    private data class HeadlessStream(
        val video: File, val durationS: Int, val detModel: String, val detVariant: String, val detBackend: String, val gpuOpts: String,
        val thermalPolicy: String = "app",
        val laneOff: Boolean = false,
        // phone_lane_fps_protocol_v1
        val laneMode: String = "sync",
        val laneModel: String = PROTO_LANE_DEFAULT,
        val laneThreads: String = LANE_THREADS_DEFAULT,
        val laneSpin: Boolean = true,
        val yuvPath: String = "direct",
        val yuvCompare: Int = 0,
        val runConfig: RunConfig = RunConfig(),
        /** realtime = paced, drops frames while busy (FPS runs); every_frame = every decoded frame processed (KITTI accuracy). */
        val replayPace: String = "realtime",
        /** app_fps_protocol_v1 L2: on = convert a decoded frame only when inference will take it (ReplayGate), one-frame slot. */
        val replayPipeline: Boolean = false,
        /** app_fps_protocol_v1 amendment 1: detector schedule, GPU backend, lane spacing override. */
        val fps: FpsConfig = FpsConfig(),
        /**
         * amendment 6 (CAL): the virtual-lane calibration of this run: the `vl_cal` extra (json of [VirtualLaneCalibration.Result.toJson]) when
         * given, else the stored one ([VirtualLaneCalStore]), else null = geometry. [vlCalSource] = "vl_cal" | "stored" | "geometry".
         */
        val vlCal: VirtualLaneCalibration.Result? = null,
        val vlCalSource: String = "geometry",
        /** amendment_12 C1: `gps_csv` extra = a file in filesDir (video_ms, speed_mps, speed_acc_mps) driving the ego speed; null = SIM as before. */
        val gpsCsv: File? = null,
        /** prototype_v2_alerts: `alerts=on` plays the alert tiers (sound + alert_* events); headless default off (measurement runs unchanged). */
        val alerts: Boolean = false,
        /** prototype_v2_alerts: `demo=1` = the interactive AppDefaults stack on a clip, alerts on, real time, ends with the clip. */
        val demo: Boolean = false,
        /** addendum_80h: wheel-path calibration of a demo replay and what it assumes; not given to the pipeline. */
        val demoCal: VirtualLaneCalibration.Result? = null,
        val demoCalNote: String = "",
        /** amendment 80: `right_path=on` = the right-wheel path warning with [vlCal]; headless default off. */
        val rightPath: Boolean = false,
    ) {
        fun toJson(): JSONObject = JSONObject().put("video", video.name).put("duration_s", durationS).put("det_model", detModel)
            .also { j -> if (alerts || demo) j.put("alerts", if (alerts) "on" else "off").put("demo", demo) }
            .also { j -> if (rightPath) j.put("right_path", "on") }
            .also { j -> demoCal?.let { j.put("demo_cal", it.toJson()).put("demo_cal_note", demoCalNote) } }
            .put("det_variant", detVariant).put("det_backend", detBackend).put("gpu_opts", gpuOpts)
            .put("thermal_policy", thermalPolicy).put("lane", if (laneOff) "off" else "on").put("gps_csv", gpsCsv?.name ?: "")
            .put("lane_mode", laneMode).put("lane_model", laneModel).put("lane_threads", laneThreads)
            .put("lane_spin", if (laneSpin) "on" else "off").put("yuv_path", yuvPath)
            .put("lane_asset", LaneVariants.ALL[laneModel]?.asset?.assetPath ?: "")
            .put("lane_sha256", LaneVariants.ALL[laneModel]?.asset?.expectedSha256 ?: "")
            .put("run_config", runConfig.toJson())
            .put("replay_pace", replayPace)
            .put("replay_pipeline", if (replayPipeline) "on" else "off")
            .put("fps_config", fps.toJson())
            .also { j ->
                // amendment_5c (S1d): the constants of ttc_gate=on40 are logged in run.json; other runs keep their run.json unchanged
                if (fps.ttcGate == TtcGate.MODE_ON40) {
                    j.put("ttc_gate_params", JSONObject().put("mode", TtcGate.MODE_ON40).put("max_range_m", TtcGate.MAX_RANGE_M_S1D)
                        .put("max_closing_mps", TtcGate.MAX_CLOSING_MPS).put("min_history_s", TtcGate.MIN_HISTORY_S)
                        .put("lead_recent_frames", TtcGate.LEAD_RECENT_FRAMES))
                } else if (fps.ttcGate == TtcGate.MODE_ON40E) {
                    // amendment_12 C1: on40 constants + the ego-relative closing bound
                    j.put("ttc_gate_params", JSONObject().put("mode", TtcGate.MODE_ON40E).put("max_range_m", TtcGate.MAX_RANGE_M_S1D)
                        .put("max_closing_mps", TtcGate.MAX_CLOSING_MPS).put("min_history_s", TtcGate.MIN_HISTORY_S)
                        .put("lead_recent_frames", TtcGate.LEAD_RECENT_FRAMES).put("ego_margin_mps", TtcGate.EGO_MARGIN_MPS)
                        .put("ego_min_mps", TtcGate.EGO_MIN_MPS))
                }
                // amendment 6 (VP): the plausibility constants of lane_vp=on are logged in run.json; other runs keep their run.json unchanged
                if (fps.laneVpFilterOn) {
                    val p = com.fa26ai71.adas.marking.LanePlausibility()
                    j.put("lane_vp_params", JSONObject().put("tol_vp_px", p.tolVpPx.toDouble()).put("tol_j_px", p.tolJPx.toDouble())
                        .put("min_width_ratio", p.minWidthRatio.toDouble()).put("max_width_ratio", p.maxWidthRatio.toDouble())
                        .put("y_ref_frac", com.fa26ai71.adas.marking.LanePlausibility.Y_REF_FRAC)
                        .put("min_accepted", com.fa26ai71.adas.marking.VanishingPoint.MIN_ACCEPTED)
                        .put("window", com.fa26ai71.adas.marking.VanishingPoint.DEFAULT_WINDOW))
                }
                // amendment 6 (VL, CAL): lane_vp / lane_virtual and the calibration used ("geometry" = none) are logged when the filter runs or a
                // calibration is present; other runs keep their run.json / headless.json unchanged
                if (fps.laneVpFilterOn || vlCal != null) {
                    j.put("lane_vp", fps.laneVp).put("lane_virtual", fps.laneVirtual)
                        .put("vl_cal", vlCal?.toJson() ?: "geometry").put("vl_cal_source", vlCalSource)
                }
            }
    }

    private var headless: HeadlessStream? = null

    /** Amendment 3 (F13): interactive runs (headless == null) use [AppDefaults]; headless runs keep their explicit extras. */
    private val laneModelId: String get() = headless?.laneModel ?: AppDefaults.LANE_MODEL
    private val thermalPolicyId: String get() = headless?.thermalPolicy ?: AppDefaults.THERMAL_POLICY
    private val fpsConfig: FpsConfig get() = headless?.fps ?: AppDefaults.interactiveFps()

    companion object {
        /** settings-dialog range / ttc keys since amendment 16 (old keys "range_estimator" / "ttc_filter" are ignored) */
        const val PREF_ALERT_SOUND = "alert_sound_v2"
        const val PREF_RIGHT_PATH = "right_path_a80"
        const val PREF_RECORD_VIDEO = "record_video"
        const val PREF_CONTINUOUS_ALARM = "field_alarm_a80d"
        const val PREF_GAP_WARNING = "gap_warning_a80f"
        /** addendum_80i: field UI (and the assumed A73 wheel path) for an interactive video replay; default on */
        const val PREF_FIELD_UI_REPLAY = "field_ui_replay_a80i"
        /** No recording with less free space than this; the file stops this far from a full disk. */
        const val VIDEO_MIN_FREE_BYTES = 1_000_000_000L
        const val VIDEO_KEEP_FREE_BYTES = 500_000_000L
        const val VIDEO_BITRATE = 4_000_000
        /** A crash or a kill loses at most the open segment. */
        const val VIDEO_SEGMENT_MS = 600_000L
        const val ANALYSIS_FRAME_AT = 60
        const val PREF_ALERT_VOLUME = "alert_volume_v2"
        const val PREF_TAILGATE = "alert_tailgate_v2"
        const val PREF_RANGE = "range_estimator_a16"
        const val PREF_TTC = "ttc_filter_a16"
        /** Prototype default detector (branch app/feat-phone-proto-20261110): E5 yolo11n D-b 544x960 fp16, LiteRT GPU tuned —
         *  the configuration chosen by phone_fps_protocol_v1 (passes G1 and phone/PC parity). "544x960_fp16_dd" = run D-d. */
        const val PROTO_DET_VARIANT = "544x960_fp16"
        /** Intent extras read into [RunConfig] (string extras: `--es range fuc --es fy 721.5377`). */
        val RUN_CONFIG_KEYS = listOf("range", "ttc", "fy", "cx", "cy", "cam_h", "bumper_m", "lead", "onset_gate")
    }
    /** Interactive runs: range / TTC choice from the settings dialog; headless runs use HeadlessStream.runConfig. */
    private var interactiveRunConfig = RunConfig()
    private val runConfig: RunConfig get() = headless?.runConfig ?: interactiveRunConfig
    private var headlessDetector: TfliteYoloDetector? = null
    private var thermalMonitor: ThermalMonitor? = null
    private var powerManager: PowerManager? = null
    private var sensorManager: SensorManager? = null
    private var locationManager: LocationManager? = null
    private var insetsController: WindowInsetsControllerCompat? = null

    private var classNames: List<String> = emptyList()
    private var modelSha: String = ""
    private var host = "127.0.0.1"
    private var port = 5600
    private var bumperOffset = 1.6
    /** addendum_80c: camera height above the road (m), interactive runs; default = the 1.5 m used before the setting existed. */
    private var cameraHeightM = DepthTtcStage.A73_CAM_H_M
    private var fyOverride: Double? = null
    /** addendum_80g: from CameraCharacteristics of the first back camera (the one CameraX binds); null = not reported. */
    private val cameraOptics: CameraOptics? by lazy { readCameraOptics() }
    private var yHorizon = 0.45f
    private var adverse = false
    private var showMetrics = false
    private var simSpeedKmh = 0
    /** addendum_80p: set by a hand move of the SIM slider in a video replay; cleared when a video starts */
    @Volatile private var simOverride = false
    private val replayGps: GpsCsvSpeed? get() = ReplaySpeed.gps(gpsCsv, simOverride)
    private var demoSpeedCamera = false
    private var laneCropTop = 0.17
    private var preferClrnet = true
    private var vehicleTypeOn = true
    private var vehicleTypeAvailable = false
    private var vtClassifier: VehicleTypeClassifier? = null
    private var markingRuntime: MarkingRuntime? = null
    private var markingSession: AutoCloseable? = null
    private var cameraProfileBase: CameraProfile? = null
    private var laneEventsOn = true
    private var lastLaneStateLogged: String? = null
    private var laneBannerText: String? = null
    private var laneBannerUntilMs = 0L
    private var showTraffic = false
    /** box_smooth=on (amendment 4, B1): display-only filter of the tracker boxes; tracks.csv / warnings / TTC / lead use the raw tracks */
    private val boxSmoother = BoxSmoother()
    private var listenPort = 5601
    private var lastThermalLogMs = 0L
    private var lastSpeedSource: String? = null
    private var activeLaneLabel = "ufld"
    private var detectorPrecision = "int8"
    private var ortEp = ""
    private var ortThreads = 2
    private var lastVideoUri: Uri? = null
    private var lastGpsCsvUri: Uri? = null
    private var gpsCsv: GpsCsvSpeed? = null
    /** Next CSV row index for stream-to-PC video GPS emission. */
    private var streamGpsEmitIndex = 0
    private var thermalStatus = PowerManager.THERMAL_STATUS_NONE
    private var batteryTempC = 25f
    private var batteryVoltageMv = 0
    private val laneFramePool = BitmapPool(2)
    private var batteryPct = 100
    private var charging = false
    /** Any power source plugged (USB / AC / wireless): runs with this true are protocol deviations for thermal/battery gates. */
    private var usbPowered = false
    private var lastDecision = ThermalPolicy.decide(0, 25f, 100, true)
    private var lastStateLogged: String? = null
    /** amendment 5 (EV): warning / warning_end rows of events.csv from the lead's warning level */
    private val warningEvents = WarningEvents()
    // prototype_v2_alerts: alert tiers + sounds (interactive: settings; headless: the alerts / demo extras, default off)
    private val alertTiers = AlertTiers()
    private val tailgateTier = TailgateTier()
    private var alertSounds: AlertSounds? = null
    // amendment 80: right-wheel path warning (interactive camera: setting; headless: extra right_path=on); set in startMode
    private val rightPathWarning = RightPathWarning()
    private val rightPathHeading = PathHeading()
    private var lastCalibLogNs = 0L
    // live camera evidence: video.mp4 (no audio) + gps.csv + lanes.csv in the run folder
    private var videoRecording: androidx.camera.video.Recording? = null
    @Volatile private var videoStartNs = 0L
    /** Segment counter of the run (a new file every [VIDEO_SEGMENT_MS] and after the app was left), its file, the last GPS fix time. */
    private var videoSegment = 0
    @Volatile private var videoFile = ""
    @Volatile private var lastGpsNs = 0L
    private var lastFieldNs = 0L
    /** Processed frames of a live camera run; frame [ANALYSIS_FRAME_AT] is saved as the pixels the range code sees. */
    private var liveFrames = 0
    // addendum_80d: continuous imminent alarm and steady banner of a live camera run
    private val fieldAlarm = FieldAlarm()
    private val gapWarning = GapWarning()
    private var safeGapWarning = true
    private val bannerText = Hold<String>(0.5)
    private var bannerTextTier = AlertTiers.Tier.NONE
    @Volatile private var liveWords: String? = null
    @Volatile private var liveAlarmNear = false
    @Volatile private var liveBannerTtc: Double? = null
    private val bannerHold = BannerHold()
    private val bannerNoHold = BannerHold(downS = BannerHold.SHORT_DOWN_S, numberS = 0.0)   // addendum_80m (a), 80n: 0.5 s
    private val bannerOnsetRange = OnsetValue()   // addendum_80m (b)
    private val gapHold = Hold<String>(1.0)
    private var continuousAlarm = true
    /** addendum_80i: PREF_FIELD_UI_REPLAY read at startMode */
    @Volatile private var fieldUiReplay = true
    /** addendum_80l: the field UI rules (FieldAlarm, GapWarning, right-path warning); off for a field_ui=false scenario */
    @Volatile private var fieldRules = true
    @Volatile private var rightPathAssumed = false
    @Volatile private var rightPathFollowsLane = true
    private lateinit var simButton: Button
    @Volatile private var fieldStatus: String? = null
    @Volatile private var fieldAlert = false
    @Volatile private var rightPathOn = false
    @Volatile private var rightPathCal: VirtualLaneCalibration.Result? = null
    @Volatile private var alertTier = AlertTiers.Tier.NONE
    /** amendment 77: the drawn [alertTier] of the last frame comes from N* (two_tier=visual), not from the lead level */
    @Volatile private var alertFromNaive = false
    private val alertsActive: Boolean get() = headless?.alerts ?: true
    /** amendment 5 (CI): cut-in warnings started in this run (the overlay beeps when it rises); processFrame thread only */
    @Volatile private var cutInEventCount = 0L
    private var thermalHeadroom = Float.NaN
    private var lastHeadroomMs = 0L
    private val totalMsHist = ArrayDeque<Double>()
    private var fpsIn = 0.0
    private var fpsOut = 0.0
    private var fpsInCount = 0
    private var fpsOutCount = 0
    private var fpsWindowStart = SystemClock.elapsedRealtime()
    private val imuBatch = JSONArray()
    private val imuLock = Any()
    private var lastDetMs = 0.0
    private var lastLaneMs = 0.0
    private var laneFrameCounter = 0
    private var lastInferAtMs = 0L
    private var streamSourceIsVideo = false
    @Volatile private var lastGps: Location? = null
    @Volatile private var destroyed = false

    private val pickVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            lastVideoUri = uri
            prefs().edit().putString("last_video", uri.toString()).apply()
            if (mode == Mode.VIDEO || (mode == Mode.STREAM && streamSourceIsVideo)) {
                startVideo(uri, stream = mode == Mode.STREAM)
            }
        }
    }
    private val pickGps = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            lastGpsCsvUri = uri
            prefs().edit().putString("last_gps_csv", uri.toString()).apply()
            loadGpsCsv(uri, toast = true)
        }
    }
    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_proto)
        home = findViewById(R.id.proto_home)
        cooling = findViewById(R.id.proto_cooling)
        controls = findViewById(R.id.proto_controls)
        preview = findViewById(R.id.proto_preview)
        videoView = findViewById(R.id.proto_video_view)
        overlay = findViewById(R.id.proto_overlay)
        simButton = findViewById(R.id.btn_sim)
        simButton.setOnClickListener { toggleSim() }
        simBar = findViewById(R.id.sim_speed_bar)
        simLabel = findViewById(R.id.sim_speed_label)
        streamStatus = findViewById(R.id.stream_status)
        coolingDetail = findViewById(R.id.cooling_detail)
        powerManager = getSystemService(PowerManager::class.java)
        sensorManager = getSystemService(SensorManager::class.java)
        locationManager = getSystemService(LocationManager::class.java)
        insetsController = WindowInsetsControllerCompat(window, window.decorView)

        ViewCompat.setOnApplyWindowInsetsListener(overlay) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        ViewCompat.setOnApplyWindowInsetsListener(home) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left + 48, bars.top + 24, bars.right + 48, bars.bottom + 24)
            insets
        }

        host = prefs().getString("host", "127.0.0.1") ?: "127.0.0.1"
        port = prefs().getInt("port", 5600)
        bumperOffset = prefs().getFloat("bumper", 1.6f).toDouble()
        cameraHeightM = prefs().getFloat("cam_h_m", DepthTtcStage.A73_CAM_H_M.toFloat()).toDouble()
        fyOverride = prefs().getFloat("fy", -1f).toDouble().takeIf { it > 0 }
        // amendment 16: new pref keys so a dialog save from before the S0 default ("app" was then the only default) does not mask it
        interactiveRunConfig = runCatching {
            RunConfig.fromExtras(mapOf("range" to (prefs().getString(PREF_RANGE, null) ?: AppDefaults.RANGE),
                "ttc" to (prefs().getString(PREF_TTC, null) ?: AppDefaults.TTC),
                "lead" to AppDefaults.LEAD, "onset_gate" to AppDefaults.ONSET_GATE))
        }.getOrDefault(AppDefaults.interactiveRunConfig())
        yHorizon = prefs().getFloat("y_horizon", 0.45f)
        adverse = prefs().getBoolean("adverse", false)
        simSpeedKmh = prefs().getInt("sim_speed", 0)
        // addendum_80d: SIM speed never survives an app restart
        demoSpeedCamera = false
        laneCropTop = prefs().getFloat("lane_crop_top", 0.17f).toDouble()
        preferClrnet = prefs().getBoolean("prefer_clrnet", true)
        detectorPrecision = prefs().getString("detector_precision", "int8") ?: "int8"
        vehicleTypeAvailable = VehicleTypeClassifier.assetsPresent(assets)
        vehicleTypeOn = prefs().getBoolean("vehicle_type_on", vehicleTypeAvailable)
        laneEventsOn = prefs().getBoolean("lane_events_on", true)
        showTraffic = prefs().getBoolean("show_traffic", false)
        listenPort = prefs().getInt("listen_port", 5601)
        simBar.progress = simSpeedKmh
        simLabel.text = "SIM speed $simSpeedKmh km/h"
        prefs().getString("last_video", null)?.let { lastVideoUri = Uri.parse(it) }
        prefs().getString("last_gps_csv", null)?.let { raw ->
            lastGpsCsvUri = Uri.parse(raw)
            loadGpsCsv(lastGpsCsvUri!!, toast = false)
        }

        findViewById<Button>(R.id.btn_mode_camera).setOnClickListener { showFieldCheck() }
        findViewById<Button>(R.id.btn_mode_video).setOnClickListener {
            startMode(Mode.VIDEO)
            showVideoQuickPicks()
        }
        findViewById<Button>(R.id.btn_mode_stream).setOnClickListener { showStreamChooser() }
        findViewById<Button>(R.id.btn_mode_pc_stream).setOnClickListener { startMode(Mode.PC_STREAM) }
        findViewById<Button>(R.id.btn_settings).setOnClickListener { showSettings() }
        // amendment 6 (CAL): setup screen of the virtual lane
        findViewById<Button>(R.id.btn_setup_lane).setOnClickListener {
            startActivity(Intent(this, CalibrationActivity::class.java))
        }
        findViewById<Button>(R.id.btn_stop_mode).setOnClickListener { stopMode() }
        findViewById<Button>(R.id.btn_screenshot).setOnClickListener { screenshot() }
        findViewById<Button>(R.id.btn_metrics_toggle).setOnClickListener {
            showMetrics = !showMetrics
            overlay.state = overlay.state.copy(showMetrics = showMetrics)
        }
        findViewById<Button>(R.id.btn_cooling_home).setOnClickListener { stopMode() }
        simBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                simSpeedKmh = progress
                simLabel.text = "SIM speed $progress km/h"
                if (fromUser) {
                    prefs().edit().putInt("sim_speed", progress).apply()
                    if (mode == Mode.CAMERA || mode == Mode.PC_STREAM) {
                        pipeline?.setDemoSpeed(demoSpeedCamera, progress.toDouble())
                    } else if (mode == Mode.VIDEO || (mode == Mode.STREAM && streamSourceIsVideo)) {
                        if (ReplaySpeed.overrides(fromUser, videoReplay = true) && !simOverride && gpsCsv != null) {
                            simOverride = true   // addendum_80p: the slider wins over the GPS CSV until the next video
                            roadTimelineCsv = null; pipeline?.setRoadTimeline(null)
                            runLogger?.event(SystemClock.elapsedRealtimeNanos(), "sim_override", "speed_kmh=$progress")
                        }
                        pipeline?.setSimSpeed(progress.toDouble(), SystemClock.elapsedRealtimeNanos())
                        lastSpeedSource = "SIM"
                    }
                }
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        val perms = mutableListOf(
            Manifest.permission.CAMERA,
            Manifest.permission.ACCESS_FINE_LOCATION,
            Manifest.permission.ACCESS_COARSE_LOCATION,
        )
        if (Build.VERSION.SDK_INT >= 33) {
            perms += Manifest.permission.READ_MEDIA_VIDEO
        } else {
            @Suppress("DEPRECATION")
            perms += Manifest.permission.READ_EXTERNAL_STORAGE
        }
        headless = parseHeadless(intent)
        // the typed focal length belongs to the live camera stream; headless replays keep the automatic value (runConfig.fy still applies)
        if (headless != null) fyOverride = null
        // addendum_80h: a demo shows the drive footage with the evaluated bumper distance, not the one saved for another car
        if (headless?.demo == true) bumperOffset = 1.6
        alertSounds = AlertSounds(this, captureFriendly = intent?.getStringExtra("alert_stream")?.trim() == "media")
        applyAlertPrefs()
        if (headless == null) permissions.launch(perms.toTypedArray())   // headless runs read an app-private clip only
        // amendment_12 C1: a headless run takes its ego speed only from the gps_csv extra (none = SIM speed, as every earlier run)
        headless?.let { h -> gpsCsv = h.gpsCsv?.let { GpsCsvSpeed.parse(it.readText()) } }

        applyBatteryIntent(
            registerReceiver(batteryReceiver, IntentFilter(Intent.ACTION_BATTERY_CHANGED)),
        )
        loadModels()
        thermalMonitor = ThermalMonitor(this) { }.also { it.start() }
        guardExecutor.execute {
            while (!destroyed) {
                try {
                    pollGuards()
                    Thread.sleep(500)
                } catch (_: InterruptedException) {
                    break
                } catch (t: Throwable) {
                    Log.e("AdasProto", "pollGuards", t)
                }
            }
        }
        overlay.state = OverlayState(
            hudVisible = false,
            batteryTempC = batteryTempC,
            batteryPct = batteryPct,
            notice = "Loading models… (0 s)",
        )
    }

    private fun prefs() = getSharedPreferences("adas_proto", MODE_PRIVATE)

    private fun loadGpsCsv(uri: Uri, toast: Boolean) {
        simOverride = false   // addendum_80p: a GPS CSV loaded by hand is used again
        try {
            contentResolver.openInputStream(uri)?.bufferedReader()?.use {
                gpsCsv = GpsCsvSpeed.parse(it.readText())
                streamGpsEmitIndex = 0
                if (toast) {
                    Toast.makeText(this, "GPS CSV loaded (${gpsCsv?.size ?: 0} rows)", Toast.LENGTH_SHORT).show()
                }
            }
        } catch (e: Exception) {
            Log.w("AdasProto", "loadGpsCsv failed: ${e.message}")
            gpsCsv = null
        }
    }

    private fun streamGpsStatusLabel(): String =
        StreamVideoGps.statusLabel(streamSourceIsVideo, gpsCsv?.size ?: 0)

    private fun loadModels() {
        modelsLoading = true
        modelsReady = false
        modelsFailedReason = null
        loadStartedAt = SystemClock.elapsedRealtime()
        loadExecutor.execute {
            try {
                Log.i("AdasProto", "loadModels: start")
                val manifestText = assets.open("models/phone_models_manifest.json").bufferedReader().use { it.readText() }
                val root = JSONObject(manifestText)
                val names = root.getJSONArray("class_names")
                classNames = (0 until names.length()).map { names.getString(it) }
                Log.i("AdasProto", "loadModels: phone manifest parsed classes=${classNames.size}")
                val selected = PhoneModelsManifest.selectDetector(
                    manifestText, imgsz = 320, precision = detectorPrecision,
                )
                val sha = selected.sha256
                val file = selected.assetPath
                modelSha = sha
                detectorPrecision = selected.precisionLabel
                val yoloAsset = ModelAsset("yolo", file, sha, "yolov8s")
                val tYolo = SystemClock.elapsedRealtime()
                var openMeta: ProtoOrt.OpenMeta? = null
                when (val r = ProtoOrt.openCpu(
                    assets, yoloAsset, File(filesDir, "models"),
                    intraOpThreads = 2,
                    metaOut = { openMeta = it },
                )) {
                    is ModelSessionOpenResult.Ready -> {
                        yoloSession = r.session
                        ortEp = openMeta?.executionProvider ?: "CPU"
                        ortThreads = openMeta?.intraOpThreads ?: 2
                        val loadMs = SystemClock.elapsedRealtime() - tYolo
                        Log.i(
                            "AdasProto",
                            "loadModels: YOLO session opened in $loadMs ms path=$file sha=$sha prec=$detectorPrecision ep=$ortEp threads=$ortThreads",
                        )
                        val laneManifest = assets.open("models/models_manifest.json").bufferedReader().use { it.readText() }
                        val laneAsset = DeploymentModelManifest.decodeStrict(
                            laneManifest, requiredIds = setOf("lane"), allowedIds = setOf("detector", "lane"),
                        ).first { it.id == "lane" }
                        Log.i("AdasProto", "loadModels: lane manifest parsed id=${laneAsset.id} type=${laneAsset.modelType}")
                        val tLane = SystemClock.elapsedRealtime()
                        when (val lr = OnnxSessionFactory.open(assets, laneAsset, File(filesDir, "models"))) {
                            is ModelSessionOpenResult.Ready -> {
                                laneRuntime = UfldLaneRuntime(lr.session)
                                Log.i("AdasProto", "loadModels: lane runtime ready in ${SystemClock.elapsedRealtime() - tLane} ms")
                            }
                            is ModelSessionOpenResult.Unavailable -> {
                                Log.e("AdasProto", "loadModels: lane unavailable ${lr.reasonCode} ${lr.detail}")
                            }
                        }
                        val tClr = SystemClock.elapsedRealtime()
                        val h = headless
                        // amendment 12 H1: HTP performance mode of the QNN lane session (opened lazily on the lane thread); burst = as before
                        QnnLaneRuntime.perfMode = fpsConfig.htpPerf
                        clrnetRuntime = LaneVariants.open(
                            assets, filesDir, laneModelId, h?.laneThreads ?: LANE_THREADS_DEFAULT, h?.laneSpin ?: true,
                            onFail = { Log.w("AdasProto", "loadModels: CLRNet unavailable $it") }, nativeLibDir = applicationInfo.nativeLibraryDir,
                        )
                        if (clrnetRuntime != null) {
                            Log.i("AdasProto", "loadModels: CLRNet ready in ${SystemClock.elapsedRealtime() - tClr} ms")
                        }
                        if (preferClrnet && clrnetRuntime != null) {
                            activeLaneLabel = "CLRNet"
                        } else if (laneRuntime != null) {
                            activeLaneLabel = "UFLD"
                        } else if (clrnetRuntime != null) {
                            activeLaneLabel = "CLRNet"
                        } else {
                            activeLaneLabel = "none"
                        }
                        Log.i("AdasProto", "loadModels: active lane preference=$activeLaneLabel preferClrnet=$preferClrnet")
                        val sizePrior = RangeSizePrior.fromJson(
                            assets.open("size_prior_v1.json").bufferedReader().use { it.readText() },
                        )
                        Log.i("AdasProto", "loadModels: size prior parsed")
                        val safeGap = SafeGapRule.fromJson(
                            assets.open("safe_gap_rule_v2.json").bufferedReader().use { it.readText() },
                        )
                        Log.i("AdasProto", "loadModels: safe gap rule parsed")
                        runCatching { vtClassifier?.close() }
                        vtClassifier = VehicleTypeClassifier.tryOpen(assets, File(filesDir, "models"))
                        vehicleTypeAvailable = vtClassifier != null
                        if (!prefs().contains("vehicle_type_on")) {
                            vehicleTypeOn = vehicleTypeAvailable
                        }
                        val vtVoter = vtClassifier?.let { VehicleTypeTrackVoter(it) }
                        Log.i(
                            "AdasProto",
                            "loadModels: vehicle_type available=$vehicleTypeAvailable on=$vehicleTypeOn",
                        )
                        runCatching { markingSession?.close() }
                        markingSession = null
                        markingRuntime = null
                        val markAsset = ModelAsset(
                            "marking",
                            AdasPipeline.MARKING_ASSET,
                            AdasPipeline.MARKING_SHA256,
                            "c16-ensemble",
                        )
                        when (val mr = OnnxSessionFactory.open(assets, markAsset, File(filesDir, "models"))) {
                            is ModelSessionOpenResult.Ready -> {
                                markingSession = mr.session
                                markingRuntime = MarkingRuntime(mr.session)
                                Log.i("AdasProto", "loadModels: MarkingRuntime ready")
                            }
                            is ModelSessionOpenResult.Unavailable -> {
                                Log.w("AdasProto", "loadModels: marking unavailable ${mr.reasonCode} ${mr.detail}")
                            }
                        }
                        cameraProfileBase = runCatching {
                            CameraProfileIo.fromJson(
                                assets.open(CameraProfileIo.BUNDLED_ASSET).bufferedReader().use { it.readText() },
                            )
                        }.onFailure {
                            Log.w("AdasProto", "loadModels: camera profile missing: ${it.message}")
                        }.getOrNull()
                        val laneEngine = cameraProfileBase?.let { LaneEventEngine(it) }
                        pipeline = AdasPipeline(
                            openE5Detector() ?: YoloDetector(r.session, classNames, 320),
                            laneRuntime,
                            clrnetRuntime,
                            sizePrior,
                            safeGap,
                            runConfig.bumperM ?: bumperOffset,
                            runConfig.fy ?: fyOverride,
                            yHorizon,
                            adverse,
                            cropTopFraction = laneCropTop,
                            preferClrnet = preferClrnet,
                            demoSpeedEnabled = demoSpeedCamera,
                            demoSpeedKmh = simSpeedKmh.toDouble(),
                            vehicleTypeOn = vehicleTypeOn && vehicleTypeAvailable,
                            vtVoter = vtVoter,
                            markingRuntime = markingRuntime,
                            laneEventEngine = laneEngine,
                            laneEventsOn = laneEventsOn,
                        ).also { it.setAsyncLane(headless?.laneMode == "async") }
                        applyDepthTtc()
                        modelsReady = true
                        modelsLoading = false
                        Log.i("AdasProto", "loadModels: pipeline ready total=${SystemClock.elapsedRealtime() - loadStartedAt} ms")
                        headless?.let { h -> runOnUiThread { startHeadless(h) } }
                        runOnUiThread {
                            overlay.state = overlay.state.copy(
                                notice = null,
                                noticeError = false,
                                batteryTempC = batteryTempC,
                                batteryPct = batteryPct,
                            )
                        }
                    }
                    is ModelSessionOpenResult.Unavailable -> {
                        val reason = "YOLO: ${r.reasonCode} ${r.detail}"
                        modelsFailedReason = reason
                        modelsLoading = false
                        Log.e("AdasProto", "loadModels: $reason")
                        runOnUiThread {
                            overlay.state = overlay.state.copy(
                                notice = reason,
                                noticeError = true,
                                hudVisible = mode != Mode.HOME,
                            )
                            Toast.makeText(this, reason, Toast.LENGTH_LONG).show()
                        }
                    }
                }
            } catch (t: Throwable) {
                val reason = "Model load: ${t.message}"
                modelsFailedReason = reason
                modelsLoading = false
                Log.e("AdasProto", "loadModels failed", t)
                runOnUiThread {
                    overlay.state = overlay.state.copy(
                        notice = reason,
                        noticeError = true,
                        hudVisible = mode != Mode.HOME,
                    )
                    Toast.makeText(this, reason, Toast.LENGTH_LONG).show()
                }
            }
        }
        // Loading notice on UI thread — never block analysisExecutor
        val loadTicker = object : Runnable {
            override fun run() {
                if (destroyed || !modelsLoading) return
                val sec = ((SystemClock.elapsedRealtime() - loadStartedAt) / 1000L).toInt()
                overlay.state = overlay.state.copy(
                    notice = "Loading models… ($sec s)",
                    noticeError = false,
                    batteryTempC = batteryTempC,
                    batteryPct = batteryPct,
                    fpsIn = fpsIn,
                    thermal = thermalName(thermalStatus),
                )
                window.decorView.postDelayed(this, 500L)
            }
        }
        window.decorView.post(loadTicker)
    }

    private fun showStreamChooser() {
        val opts = arrayOf("Stream camera", "Stream video", "Pick GPS CSV (optional)")
        android.app.AlertDialog.Builder(this)
            .setTitle("Stream to PC")
            .setItems(opts) { _, which ->
                when (which) {
                    0 -> { streamSourceIsVideo = false; startMode(Mode.STREAM); startCamera(stream = true) }
                    1 -> {
                        streamSourceIsVideo = true
                        startMode(Mode.STREAM)
                        showVideoQuickPicks(stream = true)
                    }
                    2 -> pickGps.launch(arrayOf("*/*"))
                }
            }.show()
    }

    private fun showSettings() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(48, 24, 48, 24) }
        fun field(label: String, value: String): EditText {
            box.addView(TextView(this).apply { text = label })
            return EditText(this).apply { setText(value); box.addView(this) }
        }
        val hostPortEt = field("Stream host:port", "$host:$port")
        val listenEt = field("PC stream listen port", listenPort.toString())
        val bumpEt = field("Camera-to-bumper offset m (camera đến đầu xe)", "%.2f".format(java.util.Locale.US, bumperOffset))
        val camHEt = field("Độ cao camera so với mặt đường m (0.5 - 3.5)", "%.2f".format(java.util.Locale.US, cameraHeightM))
        val fyEt = field("Tiêu cự camera fy (pixel; để trống = theo thông số máy" +
            (cameraOptics?.fyFor(1280, 720)?.let { " %.0f".format(java.util.Locale.US, it) } ?: "") +
            "; đổi xong mở lại app)", fyOverride?.toString() ?: "")
        val yhEt = field("y_horizon fraction", yHorizon.toString())
        val cropEt = field("Lane crop top (0-0.6)", laneCropTop.toString())
        box.addView(TextView(this).apply { text = "Demo / SIM speed (km/h)" })
        val simEt = EditText(this).apply { setText(simSpeedKmh.toString()); box.addView(this) }
        val demoCam = android.widget.CheckBox(this).apply {
            text = "Demo speed (SIM) in CAMERA mode"; isChecked = demoSpeedCamera; box.addView(this)
        }
        val adv = android.widget.CheckBox(this).apply {
            text = "Adverse weather (2x gap)"; isChecked = adverse; box.addView(this)
        }
        val traffic = android.widget.CheckBox(this).apply {
            text = "Show traffic lights/signs"; isChecked = showTraffic; box.addView(this)
        }
        val clr = android.widget.CheckBox(this).apply {
            text = "Lane model CLRNet (else UFLD)"; isChecked = preferClrnet; box.addView(this)
        }
        val vtToggle = android.widget.CheckBox(this).apply {
            text = if (vehicleTypeAvailable) {
                "Vehicle type on lead (size-prior blend)"
            } else {
                "Vehicle type (assets missing)"
            }
            isChecked = vehicleTypeOn && vehicleTypeAvailable
            isEnabled = vehicleTypeAvailable
            box.addView(this)
        }
        val laneEvToggle = android.widget.CheckBox(this).apply {
            text = "Lane marking + crossing events"
            isChecked = laneEventsOn
            box.addView(this)
        }
        box.addView(TextView(this).apply { text = "Detector precision: int8 (default) | fp32" })
        val precFp32 = android.widget.CheckBox(this).apply {
            text = "Use fp32 detector (default: int8)"; isChecked = detectorPrecision == "fp32"; box.addView(this)
        }
        // prototype_v2_alerts: alert sound on/off + volume, tailgating tier (amendment 70, gate FAIL -> default off, visual only)
        val alertSoundCb = android.widget.CheckBox(this).apply {
            text = "Âm cảnh báo (ting = chú ý, bíp dồn = phanh)"; isChecked = prefs().getBoolean(PREF_ALERT_SOUND, true); box.addView(this)
        }
        box.addView(TextView(this).apply { text = "Âm lượng cảnh báo" })
        val alertVol = android.widget.SeekBar(this).apply {
            max = 100; progress = (prefs().getFloat(PREF_ALERT_VOLUME, 0.8f) * 100).toInt(); box.addView(this)
        }
        val tailgateCb = android.widget.CheckBox(this).apply {
            text = "Cảnh báo bám đuôi (thử nghiệm, chỉ hiển thị)"; isChecked = prefs().getBoolean(PREF_TAILGATE, false); box.addView(this)
        }
        val alarmCb = android.widget.CheckBox(this).apply {
            text = "Cảnh báo khẩn liên tục khi xe chạy > 5 km/h (gần ≤ 3 m hoặc TTC ≤ 1.5 s)"
            isChecked = prefs().getBoolean(PREF_CONTINUOUS_ALARM, true); box.addView(this)
        }
        val gapCb = android.widget.CheckBox(this).apply {
            text = "Cảnh báo khoảng cách an toàn (mức 1): luật từ 60 km/h, quy tắc 2 giây dưới 60"
            isChecked = prefs().getBoolean(PREF_GAP_WARNING, true); box.addView(this)
        }
        val recordCb = android.widget.CheckBox(this).apply {
            text = "Quay video khi chạy camera (không ghi tiếng, khoảng 1.8 GB/giờ)"
            isChecked = prefs().getBoolean(PREF_RECORD_VIDEO, true); box.addView(this)
        }
        val rightPathCb = android.widget.CheckBox(this).apply {
            text = "Cảnh báo vật trên đường bánh phải (thử nghiệm, cần Setup lane ảo)"
            isChecked = prefs().getBoolean(PREF_RIGHT_PATH, true); box.addView(this)
        }
        val fieldReplayCb = android.widget.CheckBox(this).apply {
            text = "Field-UI cho video replay (minh hoạ, không phải hệ đã đánh giá; vệt bánh xe A73 giả định)"
            isChecked = prefs().getBoolean(PREF_FIELD_UI_REPLAY, true); box.addView(this)
        }
        val rangeEt = field("Range estimator: app | v2m | fuc", interactiveRunConfig.range)
        val ttcEt = field("TTC filter: app | ls5 | ekf_h", interactiveRunConfig.ttc)
        android.app.AlertDialog.Builder(this).setTitle("Settings").setView(android.widget.ScrollView(this).apply { addView(box) })
            .setPositiveButton("Save") { _, _ ->
                prefs().edit().putBoolean(PREF_ALERT_SOUND, alertSoundCb.isChecked).putFloat(PREF_ALERT_VOLUME, alertVol.progress / 100f)
                    .putBoolean(PREF_TAILGATE, tailgateCb.isChecked).putBoolean(PREF_RIGHT_PATH, rightPathCb.isChecked).putBoolean(PREF_RECORD_VIDEO, recordCb.isChecked).putBoolean(PREF_CONTINUOUS_ALARM, alarmCb.isChecked).putBoolean(PREF_GAP_WARNING, gapCb.isChecked)
                    .putBoolean(PREF_FIELD_UI_REPLAY, fieldReplayCb.isChecked).apply()
                applyAlertPrefs()
                val hp = hostPortEt.text.toString().ifBlank { "127.0.0.1:5600" }
                val parts = hp.split(":")
                host = parts.getOrNull(0)?.ifBlank { "127.0.0.1" } ?: "127.0.0.1"
                port = parts.getOrNull(1)?.toIntOrNull() ?: 5600
                listenPort = listenEt.text.toString().toIntOrNull() ?: 5601
                bumperOffset = bumpEt.text.toString().toDoubleOrNull() ?: 1.6
                // a comma is accepted as the decimal mark; anything outside 0.5..3.5 keeps the old value
                val camHTyped = camHEt.text.toString().trim().replace(',', '.').toDoubleOrNull()
                if (camHTyped != null && camHTyped in 0.5..3.5) cameraHeightM = camHTyped
                else Toast.makeText(this, "Độ cao không hợp lệ, giữ $cameraHeightM m", Toast.LENGTH_LONG).show()
                fyOverride = fyEt.text.toString().toDoubleOrNull()
                yHorizon = yhEt.text.toString().toFloatOrNull() ?: 0.45f
                laneCropTop = cropEt.text.toString().toDoubleOrNull()?.coerceIn(0.0, 0.6) ?: 0.17
                simSpeedKmh = simEt.text.toString().toIntOrNull()?.coerceIn(0, 130) ?: simSpeedKmh
                demoSpeedCamera = demoCam.isChecked
                adverse = adv.isChecked
                showTraffic = traffic.isChecked
                preferClrnet = clr.isChecked
                vehicleTypeOn = vtToggle.isChecked && vehicleTypeAvailable
                laneEventsOn = laneEvToggle.isChecked
                interactiveRunConfig = runCatching {
                    RunConfig.fromExtras(mapOf("range" to rangeEt.text.toString(), "ttc" to ttcEt.text.toString(),
                        "lead" to interactiveRunConfig.lead, "onset_gate" to interactiveRunConfig.onsetGate))
                }.getOrElse { Toast.makeText(this, "range/ttc: ${it.message}", Toast.LENGTH_LONG).show(); interactiveRunConfig }
                applyDepthTtc()
                val prevPrec = detectorPrecision
                detectorPrecision = if (precFp32.isChecked) "fp32" else "int8"
                simBar.progress = simSpeedKmh
                simLabel.text = "SIM speed $simSpeedKmh km/h"
                prefs().edit()
                    .putString("host", host).putInt("port", port)
                    .putInt("listen_port", listenPort)
                    .putFloat("bumper", bumperOffset.toFloat())
                    .putFloat("cam_h_m", cameraHeightM.toFloat())
                    .putFloat("fy", (fyOverride ?: -1.0).toFloat())
                    .putFloat("y_horizon", yHorizon)
                    .putFloat("lane_crop_top", laneCropTop.toFloat())
                    .putBoolean("adverse", adverse)
                    .putBoolean("demo_speed_camera", demoSpeedCamera)
                    .putBoolean("show_traffic", showTraffic)
                    .putBoolean("prefer_clrnet", preferClrnet)
                    .putBoolean("vehicle_type_on", vehicleTypeOn)
                    .putBoolean("lane_events_on", laneEventsOn)
                    .putString("detector_precision", detectorPrecision)
                    .putInt("sim_speed", simSpeedKmh)
                    .putString(PREF_RANGE, interactiveRunConfig.range)
                    .putString(PREF_TTC, interactiveRunConfig.ttc)
                    .apply()
                pipeline?.setAdverse(adverse)
                pipeline?.setCropTopFraction(laneCropTop)
                pipeline?.setPreferClrnet(preferClrnet)
                pipeline?.setVehicleTypeOn(vehicleTypeOn && vehicleTypeAvailable)
                pipeline?.setLaneEventsOn(laneEventsOn)
                pipeline?.setDemoSpeed(demoSpeedCamera && (mode == Mode.CAMERA || mode == Mode.PC_STREAM), simSpeedKmh.toDouble())
                activeLaneLabel = when {
                    preferClrnet && clrnetRuntime != null -> "CLRNet"
                    laneRuntime != null -> "UFLD"
                    clrnetRuntime != null -> "CLRNet"
                    else -> "none"
                }
                Log.i(
                    "AdasProto",
                    "settings: lane=$activeLaneLabel cropTop=$laneCropTop demoCam=$demoSpeedCamera prec=$detectorPrecision",
                )
                if (prevPrec != detectorPrecision) {
                    Log.i("AdasProto", "settings: detector precision changed $prevPrec -> $detectorPrecision; reloading models")
                    loadModels()
                }
            }.setNegativeButton("Cancel", null).show()
    }

    private fun enterImmersive() {
        insetsController?.hide(WindowInsetsCompat.Type.systemBars())
        insetsController?.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    }

    private fun exitImmersive() {
        insetsController?.show(WindowInsetsCompat.Type.systemBars())
    }

    private fun startMode(m: Mode, scenarioFieldUi: Boolean? = null) {
        stopMode(keepHome = false)
        pipeline?.clear()
        boxSmoother.reset()
        warningEvents.reset()
        cutInEventCount = 0L
        mode = m
        home.visibility = View.GONE
        controls.visibility = View.VISIBLE
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        enterImmersive()
        val settings = JSONObject().put("host", host).put("port", port).put("bumper", bumperOffset)
            .put("cam_h_setting", if (headless == null) cameraHeightM else JSONObject.NULL)
            .put("fy_override", fyOverride ?: JSONObject.NULL)
            .put("headless", headless?.toJson() ?: JSONObject.NULL)
            .put("detector_backend", headlessDetector?.backend ?: "ort_cpu")
            .put("adverse", adverse).put("y_horizon", yHorizon)
            .put("run_config", runConfig.toJson())
            // amendment 16 done_check: an interactive run (no headless extras) logs the defaults it runs with
            .put("interactive", if (headless != null) JSONObject.NULL else JSONObject().put("fps", fpsConfig.toJson())
                .put("lane_model", laneModelId).put("thermal_policy", thermalPolicyId))
            .put("charging", charging).put("usb_powered", usbPowered)
            .put("battery_temp_start_c", batteryTempC.toDouble()).put("battery_pct_start", batteryPct)
            .put("model_sha256", JSONObject()
                .put("detector", modelSha)
                .put("lane", LaneVariants.ALL[laneModelId]?.asset?.expectedSha256 ?: "")
                .put("depth_ttc_sources", depthParams?.sources ?: JSONObject.NULL))
        // amendment 80: off = nothing added to run.json
        val demoCal = headless?.takeIf { it.demo }?.demoCal
        fieldUiReplay = FieldUiMode.replaySetting(scenarioFieldUi, prefs().getBoolean(PREF_FIELD_UI_REPLAY, true))
        fieldRules = FieldUiMode.rules(scenarioFieldUi)
        // addendum_80i: an interactive replay with the field UI draws the assumed A73 wheel path (never the saved camera calibration)
        val replayCal = if (headless == null && m == Mode.VIDEO && fieldUiReplay && prefs().getBoolean(PREF_RIGHT_PATH, true)) {
            A73AssumedCal.result()
        } else null
        rightPathOn = demoCal != null || replayCal != null ||
            (headless?.rightPath ?: (m == Mode.CAMERA && prefs().getBoolean(PREF_RIGHT_PATH, true)))
        rightPathAssumed = demoCal != null || replayCal != null
        rightPathFollowsLane = FieldUiMode.wheelPathFollowsLane(assumedReplayCal = replayCal != null)
        rightPathCal = demoCal ?: replayCal ?: if (rightPathOn) activeCalibration() else null
        rightPathWarning.reset()
        rightPathHeading.reset()
        lastCalibLogNs = 0L
        if (rightPathOn) settings.put("right_path", rightPathCal?.toJson()?.put("assumed", rightPathAssumed)?.put("locked", !rightPathFollowsLane) ?: "no_calibration")
        if (headless == null && m == Mode.VIDEO) settings.put("field_ui_replay", fieldUiReplay)
            .put("field_ui_source", if (scenarioFieldUi != null) "scenario" else "setting").put("field_rules", fieldRules)
        // lanes.csv is written by LaneLog (the RunLogger one has no vp columns, see amendment 6)
        runLogger = RunLogger(this, m.name.lowercase(), modelSha, settings, lanesCsv = false)
        val liveCamera = headless == null && m == Mode.CAMERA
        videoStartNs = 0L
        videoSegment = 0
        videoFile = ""
        lastGpsNs = 0L
        lastFieldNs = 0L
        liveFrames = 0
        fieldAlarm.reset()
        bannerHold.reset()
        bannerNoHold.reset()
        bannerOnsetRange.reset()
        gapHold.reset()
        continuousAlarm = prefs().getBoolean(PREF_CONTINUOUS_ALARM, true)
        safeGapWarning = prefs().getBoolean(PREF_GAP_WARNING, true)
        gapWarning.reset()
        bannerText.reset()
        bannerTextTier = AlertTiers.Tier.NONE
        liveWords = null
        simButton.visibility = if (headless == null && m == Mode.CAMERA) View.VISIBLE else View.GONE
        fieldStatus = null
        laneLog = if (headless?.fps?.laneLog == true || liveCamera) runLogger?.let { LaneLog(it.dir) } else null
        // Video stream-to-PC uses CSV GPS only — never phone LocationManager / IMU.
        val skipPhoneSensors = m == Mode.PC_STREAM || (m == Mode.STREAM && streamSourceIsVideo)
        if (!skipPhoneSensors) startSensors()
        val loadNotice = when {
            modelsFailedReason != null -> modelsFailedReason
            modelsLoading -> {
                val sec = ((SystemClock.elapsedRealtime() - loadStartedAt) / 1000L).toInt()
                "Loading models… ($sec s)"
            }
            else -> null
        }
        overlay.state = OverlayState(
            hudVisible = true,
            showMetrics = showMetrics,
            batteryTempC = batteryTempC,
            batteryPct = batteryPct,
            thermal = thermalName(thermalStatus),
            notice = loadNotice,
            noticeError = modelsFailedReason != null,
        )
        pipeline?.setCropTopFraction(laneCropTop)
        pipeline?.setPreferClrnet(preferClrnet)
        pipeline?.setDemoSpeed(demoSpeedCamera && (m == Mode.CAMERA || m == Mode.PC_STREAM), simSpeedKmh.toDouble())
        when (m) {
            Mode.CAMERA -> {
                startCamera(stream = false)
                if (demoSpeedCamera) {
                    simBar.visibility = View.VISIBLE
                    simLabel.visibility = View.VISIBLE
                }
            }
            Mode.VIDEO -> {
                simBar.visibility = View.VISIBLE
                simLabel.visibility = View.VISIBLE
                videoView.visibility = View.GONE
                // addendum_80h: the demo takes its speed from the clip, so the SIM slider is not shown
                if (headless?.demo == true) { simBar.visibility = View.GONE; simLabel.visibility = View.GONE }
            }
            Mode.STREAM -> startStreamSender()
            Mode.PC_STREAM -> {
                videoView.visibility = View.VISIBLE
                startPcReceiver()
            }
            Mode.HOME -> {}
        }
    }

    private fun showVideoQuickPicks(stream: Boolean = false) {
        val dir = File("/sdcard/Movies/AdasProto")
        val files = if (dir.isDirectory) {
            dir.listFiles { f -> f.extension.lowercase() in setOf("mp4", "mkv") }?.sortedBy { it.name }.orEmpty()
        } else {
            emptyList()
        }
        // Built-in scenarios (assets/scenarios) come first: clip + its GPS CSV load together.
        val scenarios = ScenarioCatalog.load(this)
        val labels = ArrayList<String>()
        scenarios.forEach { labels += "▶ ${it.label}" }
        labels += "Pick with SAF…"
        if (lastVideoUri != null) labels += "Last video"
        files.forEach { labels += it.name }
        android.app.AlertDialog.Builder(this)
            .setTitle("Video source")
            .setItems(labels.toTypedArray()) { _, pos ->
                if (pos < scenarios.size) {
                    startScenario(scenarios[pos], stream)
                    return@setItems
                }
                val which = pos - scenarios.size
                when {
                    which == 0 -> pickVideo.launch(arrayOf("video/*"))
                    which == 1 && lastVideoUri != null -> startVideo(lastVideoUri!!, stream)
                    else -> {
                        val idx = which - (if (lastVideoUri != null) 2 else 1)
                        if (idx in files.indices) {
                            val uri = Uri.fromFile(files[idx])
                            lastVideoUri = uri
                            autoPairGps(files[idx])
                            startVideo(uri, stream)
                        }
                    }
                }
            }
            .setNeutralButton("GPS CSV") { _, _ -> pickGps.launch(arrayOf("*/*")) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    /** Built-in scenario: copy the clip out of the APK once (background), load its GPS CSV, then replay. */
    private fun startScenario(s: Scenario, stream: Boolean) {
        Toast.makeText(this, "Scenario ${s.id} · ${s.title}\n${s.description}", Toast.LENGTH_LONG).show()
        Thread {
            try {
                val clip = ScenarioCatalog.clipFile(this, s)
                val gps = GpsCsvSpeed.parse(ScenarioCatalog.gpsText(this, s))
                runOnUiThread {
                    // addendum_80k: the scenario's own field_ui decides, silently; restart the VIDEO mode so run.json and the
                    // field UI / assumed wheel path state follow it (the run dir made when the button was pressed stays empty)
                    if (headless == null && mode == Mode.VIDEO && s.fieldUi != null) startMode(Mode.VIDEO, scenarioFieldUi = s.fieldUi)
                    gpsCsv = gps
                    streamGpsEmitIndex = 0
                    Log.i("AdasProto", "scenario ${s.id} '${s.title}': GPS CSV loaded (${gps.size} rows)")
                    val uri = Uri.fromFile(clip)
                    lastVideoUri = uri
                    startVideo(uri, stream)
                }
            } catch (e: Exception) {
                Log.w("AdasProto", "scenario ${s.id} failed: ${e.message}")
                runOnUiThread { Toast.makeText(this, "Scenario ${s.id} failed: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }.start()
    }

    /** A user clip <name>.mp4 next to <name>_gps.csv (or <name>.csv) gets that GPS loaded automatically. */
    private fun autoPairGps(video: File) {
        val base = video.nameWithoutExtension
        val csv = listOf(File(video.parentFile, "${base}_gps.csv"), File(video.parentFile, "$base.csv")).firstOrNull { it.isFile } ?: return
        try {
            gpsCsv = GpsCsvSpeed.parse(csv.readText())
            streamGpsEmitIndex = 0
            Toast.makeText(this, "GPS CSV loaded (${gpsCsv?.size ?: 0} rows): ${csv.name}", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Log.w("AdasProto", "autoPairGps failed: ${e.message}")
        }
    }

    private fun startPcReceiver() {
        pcReceiver?.stop()
        pcReceiver = PcStreamReceiver(
            listenPort,
            onFrame = { bmp, tNs ->
                runOnUiThread { videoView.setImageBitmap(bmp) }
                try {
                    PerfStages.time("frame") { processFrame(bmp, tNs, videoMs = null, stream = false) }
                } catch (err: Throwable) {
                    Log.e("AdasProto", "pc processFrame", err)
                }
                updatePcStreamStatus()
            },
            onGps = { speed, acc, tNs ->
                pipeline?.onGps(speed, acc, tNs, source = "GPS(PC)")
            },
            onImu = { sensor, x, y, z, tNs ->
                if (sensor == "accel") {
                    pipeline?.onAccel(x, y, z, tNs)
                }
            },
            onStatus = { msg ->
                runOnUiThread {
                    val st = pcReceiver?.stats()
                    if (st != null && st.connected) {
                        streamStatus.text = pcStatusText(st)
                    } else {
                        streamStatus.text = msg
                    }
                }
            },
        ).also { it.start() }
        streamStatus.text = "listening :" + listenPort + " (adb forward tcp:" + listenPort + " tcp:" + listenPort + ")"
    }

    private fun pcStatusText(st: PcStreamStats): String =
        "rx=%.1f proc=%.1f drop=%d %s".format(
            st.rxFps, st.procFps, st.dropped,
            if (st.connected) "connected" else "disconnected",
        )

    private fun updatePcStreamStatus() {
        if (mode != Mode.PC_STREAM) return
        val st = pcReceiver?.stats() ?: return
        runOnUiThread { streamStatus.text = pcStatusText(st) }
    }

    private fun startStreamSender() {
        streamGpsEmitIndex = 0
        streamSender = StreamSender(
            host, port, UUID.randomUUID().toString(),
            "${Build.MANUFACTURER} ${Build.MODEL}",
            if (streamSourceIsVideo) "video" else "camera",
            null, 10.0,
        ).also { it.start() }
    }

    private fun selector(): ResolutionSelector = ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
        .setResolutionStrategy(
            ResolutionStrategy(
                android.util.Size(1280, 720),
                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
            ),
        ).build()

    private fun startCamera(stream: Boolean) {
        preview.visibility = View.VISIBLE
        if (stream && streamSender == null) startStreamSender()
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            val previewUse = Preview.Builder().setResolutionSelector(selector()).build().also {
                it.surfaceProvider = preview.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder().setResolutionSelector(selector())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build().also {
                    it.setAnalyzer(analysisExecutor) { image ->
                        try {
                            onCameraFrame(image, stream)
                        } catch (t: Throwable) {
                            Log.e("AdasProto", "analyzer", t)
                            image.close()
                        }
                    }
                }
            provider.unbindAll()
            val video = if (!stream && headless == null && prefs().getBoolean(PREF_RECORD_VIDEO, true)) videoUseCase() else null
            val bound = video != null && runCatching {
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUse, analysis, video)
            }.onFailure { Log.w("AdasProto", "camera cannot add video", it) }.isSuccess
            if (bound) {
                startRecording(video!!)
            } else {
                if (video != null) {
                    runLogger?.event(SystemClock.elapsedRealtimeNanos(), "video_unavailable", "bind failed")
                    Toast.makeText(this, "Máy không quay video cùng lúc được", Toast.LENGTH_LONG).show()
                    provider.unbindAll()
                }
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUse, analysis)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun videoUseCase(): androidx.camera.video.VideoCapture<androidx.camera.video.Recorder> {
        val quality = androidx.camera.video.QualitySelector.from(
            androidx.camera.video.Quality.HD,
            androidx.camera.video.FallbackStrategy.lowerQualityOrHigherThan(androidx.camera.video.Quality.HD),
        )
        val recorder = androidx.camera.video.Recorder.Builder().setQualitySelector(quality).setTargetVideoEncodingBitRate(VIDEO_BITRATE).build()
        return androidx.camera.video.VideoCapture.withOutput(recorder)
    }

    /** video.mp4 of the run folder, without audio (the beeps are in events.csv). video_start carries t_ns; video_end is only written when the recording stops while the run is still open (Stop closes the log first). */
    private fun startRecording(video: androidx.camera.video.VideoCapture<androidx.camera.video.Recorder>) {
        val logger = runLogger ?: return
        val free = logger.dir.usableSpace
        if (free < VIDEO_MIN_FREE_BYTES) {
            logger.event(SystemClock.elapsedRealtimeNanos(), "video_unavailable", "free_bytes=$free")
            Toast.makeText(this, "Bộ nhớ còn ít, KHÔNG quay video", Toast.LENGTH_LONG).show()
            return
        }
        val name = FieldCheck.videoFileName(++videoSegment)
        val options = androidx.camera.video.FileOutputOptions.Builder(File(logger.dir, name))
            .setFileSizeLimit(free - VIDEO_KEEP_FREE_BYTES).setDurationLimitMillis(VIDEO_SEGMENT_MS).build()
        var mine: androidx.camera.video.Recording? = null
        mine = runCatching {
            video.output.prepareRecording(this, options).start(ContextCompat.getMainExecutor(this)) { e ->
                when (e) {
                    is androidx.camera.video.VideoRecordEvent.Start -> {
                        videoStartNs = SystemClock.elapsedRealtimeNanos()
                        videoFile = name
                        logger.event(videoStartNs, "video_start", "file=$name audio=false")
                        Toast.makeText(this, "Đang quay video", Toast.LENGTH_SHORT).show()
                    }
                    is androidx.camera.video.VideoRecordEvent.Finalize -> {
                        Log.i("AdasProto", "video finalized error=${e.error} bytes=${e.recordingStats.numBytesRecorded}")
                        logger.event(SystemClock.elapsedRealtimeNanos(), "video_end", "error=${e.error}")
                        // still the current recording = it ended by itself: next segment on the time limit, else say so
                        if (videoRecording != null && videoRecording === mine) {
                            videoRecording = null
                            videoStartNs = 0L
                            if (e.error == androidx.camera.video.VideoRecordEvent.Finalize.ERROR_DURATION_LIMIT_REACHED) {
                                startRecording(video)
                            } else {
                                Toast.makeText(this, "Video DỪNG, mã lỗi ${e.error}", Toast.LENGTH_LONG).show()
                            }
                        }
                    }
                    else -> Unit
                }
            }
        }.onFailure {
            Log.w("AdasProto", "recording", it)
            logger.event(SystemClock.elapsedRealtimeNanos(), "video_unavailable", it.javaClass.simpleName)
        }.getOrNull()
        videoRecording = mine
    }

    /** addendum_80d: SIM button of the camera screen: slider speed instead of GPS, for table-top tests. */
    private fun toggleSim() {
        demoSpeedCamera = !demoSpeedCamera
        if (demoSpeedCamera && simSpeedKmh == 0) simSpeedKmh = 20
        simBar.progress = simSpeedKmh
        simLabel.text = "SIM speed $simSpeedKmh km/h"
        simBar.visibility = if (demoSpeedCamera) View.VISIBLE else View.GONE
        simLabel.visibility = simBar.visibility
        pipeline?.setDemoSpeed(demoSpeedCamera, simSpeedKmh.toDouble())
        runLogger?.event(SystemClock.elapsedRealtimeNanos(), "sim_speed", if (demoSpeedCamera) "on kmh=$simSpeedKmh" else "off")
    }

    private fun readCameraOptics(): CameraOptics? = runCatching {
        val manager = getSystemService(android.hardware.camera2.CameraManager::class.java)
        val back = manager.cameraIdList.map { manager.getCameraCharacteristics(it) }.first {
            it.get(android.hardware.camera2.CameraCharacteristics.LENS_FACING) == android.hardware.camera2.CameraCharacteristics.LENS_FACING_BACK
        }
        val sensor = back.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val pixels = back.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val active = back.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        CameraOptics.of(
            back.get(android.hardware.camera2.CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull(),
            sensor?.width, sensor?.height, pixels?.width, pixels?.height, active?.width(), active?.height(),
        )
    }.onFailure { Log.w("AdasProto", "camera optics", it) }.getOrNull()

    /** addendum_80h: the live camera, or a demo=1 replay recorded to show it. Presentation only. */
    private val fieldUi: Boolean get() =
        FieldUiMode.enabled(headless?.demo, mode == Mode.CAMERA, mode == Mode.VIDEO, fieldUiReplay)

    private fun stopRecording() {
        val r = videoRecording
        videoRecording = null
        videoStartNs = 0L
        r?.stop()
    }

    private fun fieldInput(): FieldCheck.Input {
        val audio = getSystemService(android.media.AudioManager::class.java)
        val notes = getSystemService(android.app.NotificationManager::class.java)
        return FieldCheck.Input(
            batteryPct = batteryPct, charging = charging || usbPowered, batteryTempC = batteryTempC,
            freeBytes = (getExternalFilesDir(null) ?: filesDir).usableSpace,
            mediaVolume = audio.getStreamVolume(android.media.AudioManager.STREAM_MUSIC),
            mediaVolumeMax = audio.getStreamMaxVolume(android.media.AudioManager.STREAM_MUSIC),
            ringerNormal = audio.ringerMode == android.media.AudioManager.RINGER_MODE_NORMAL,
            doNotDisturb = notes.currentInterruptionFilter != android.app.NotificationManager.INTERRUPTION_FILTER_ALL,
            gpsEnabled = runCatching { locationManager?.isProviderEnabled(LocationManager.GPS_PROVIDER) == true }.getOrDefault(false),
            recordVideo = prefs().getBoolean(PREF_RECORD_VIDEO, true), rightPathOn = prefs().getBoolean(PREF_RIGHT_PATH, true),
            calibrated = VirtualLaneCalStore.load(this) != null, fy = fyOverride, bumperM = bumperOffset, cameraHeightM = cameraHeightM,
            simSpeed = demoSpeedCamera, autoFy = cameraOptics?.fyFor(1280, 720),
        )
    }

    /** Checklist before the live camera; the driver can still start with warnings. */
    private fun showFieldCheck() {
        val input = fieldInput()
        val lines = FieldCheck.lines(input)
        val bad = lines.count { !it.ok }
        val text = lines.joinToString("\n") { (if (it.ok) "✅ " else "⚠️ ") + it.text } +
            "\n\nKhi chạy: không rời app, bấm Stop khi xong. Người ngồi cạnh thao tác, tài xế không nhìn máy."
        val view = TextView(this).apply { this.text = text; textSize = 16f; setPadding(48, 16, 48, 16) }
        android.app.AlertDialog.Builder(this)
            .setTitle(if (bad == 0) "Sẵn sàng" else "Còn $bad mục cần xem")
            .setView(android.widget.ScrollView(this).apply { addView(view) })
            .setPositiveButton("Bắt đầu") { _, _ -> startMode(Mode.CAMERA) }
            .setNeutralButton("Tăng âm lượng") { _, _ ->
                getSystemService(android.media.AudioManager::class.java).setStreamVolume(
                    android.media.AudioManager.STREAM_MUSIC, FieldCheck.mediaVolumeTarget(input.mediaVolumeMax), 0,
                )
                showFieldCheck()
            }
            .setNegativeButton("Quay lại", null)
            .show()
    }

    private fun startVideo(uri: Uri, stream: Boolean = false) {
        simOverride = false   // addendum_80p: every video starts with its GPS CSV (if any)
        videoView.visibility = View.GONE
        if (stream && streamSender == null) startStreamSender()
        videoReplay?.stop()
        val everyFrame = headless?.replayPace == "every_frame"
        val pipelineOn = headless?.replayPipeline == true && !everyFrame
        val demo = headless?.demo == true
        videoReplay = VideoReplay(this, uri, directYuv = headless?.yuvPath != "jpeg", loop = headless != null && !everyFrame && !demo,
            compareFrames = headless?.yuvCompare ?: 0, compareOut = runLogger?.dir?.let { File(it, "yuv_compare.csv") },
            realtime = !everyFrame,
            // every_frame and demo=1: the run ends with the clip (duration_s is only an upper bound)
            onEos = if (everyFrame) ({ runOnUiThread { finishHeadless() } })
            else if (demo) ({ runOnUiThread { android.os.Handler(mainLooper).postDelayed({ finishHeadless() }, 3000L) } })   // hold the last frame 3 s
            else null,
            wantFrame = if (pipelineOn) ({ replayWant() }) else null) { bmp, tNs, videoMs ->
            // Apply SIM/GPS speed even when this frame skips inference.
            val gpsSample = replayGps?.at(videoMs.toDouble())
            if (gpsSample != null) {
                pipeline?.onGps(gpsSample.speedMps, gpsSample.speedAccMps, tNs, source = "GPS")
                lastSpeedSource = "GPS"
            } else {
                pipeline?.setSimSpeed(simSpeedKmh.toDouble(), tNs)
                lastSpeedSource = "SIM"
            }
            feedRoad(pipeline, videoMs)
            val hudSpeed = if (gpsSample != null) gpsSample.speedMps * 3.6 else simSpeedKmh.toDouble()
            val hudSrc = if (gpsSample != null) "GPS" else "SIM"
            // Always paint the decoded frame on the overlay (camera preview unused).
            runOnUiThread {
                overlay.replayBackground = bmp
                overlay.state = overlay.state.copy(
                    srcW = bmp.width,
                    srcH = bmp.height,
                    fitCenter = true,
                    hudVisible = true,
                    speedKmh = hudSpeed,
                    speedSource = hudSrc,
                )
            }
            if (headless?.replayPace == "every_frame") {
                // KITTI accuracy runs: block the decoder until this frame is processed, so no frame is dropped
                while (inferBusy.get()) Thread.sleep(1)
                try {
                    analysisExecutor.submit { PerfStages.time("frame") { processFrame(bmp, tNs, videoMs, stream) } }.get()
                } catch (t: Throwable) {
                    Log.e("AdasProto", "video processFrame (every_frame)", t)
                }
                return@VideoReplay
            }
            if (pipelineOn) {
                // app_fps_protocol_v1 L2: keep the newest converted frame; one pump runs processFrame back to back (cap gated in replayWant)
                if (replaySlot.offer(Triple(bmp, tNs, videoMs)) != null) pipelineReplaced.incrementAndGet()
                pumpReplay(stream)
                return@VideoReplay
            }
            // Do not block the decoder thread on inference — drop if busy.
            if (inferBusy.get()) return@VideoReplay
            analysisExecutor.execute {
                try {
                    PerfStages.time("frame") { processFrame(bmp, tNs, videoMs, stream) }
                } catch (t: Throwable) {
                    Log.e("AdasProto", "video processFrame", t)
                }
            }
        }.also { it.start() }
    }

    private fun onCameraFrame(image: ImageProxy, stream: Boolean) {
        try {
            val bmp = upright(image)
            processFrame(bmp, SystemClock.elapsedRealtimeNanos(), null, stream)
        } finally {
            image.close()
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

    private fun metricsOverlay(
        srcW: Int,
        srcH: Int,
        notice: String? = null,
        noticeError: Boolean = false,
        tracks: List<Track> = emptyList(),
        lanes: List<List<Pair<Float, Float>>> = emptyList(),
        leadId: Int? = null,
        leadHeld: Boolean = false,
        state: String = if (mode == Mode.HOME) "UNKNOWN" else overlay.state.state,
        speedKmh: Double? = null,
        speedSource: String? = lastSpeedSource,
        requiredGapM: Double? = null,
        rangeM: Double? = null,
        marginM: Double? = null,
        ttcS: Double? = null,
        detMs: Double = lastDetMs,
        laneMs: Double = lastLaneMs,
        totalP50: Double = 0.0,
        totalP95: Double = 0.0,
        egoMarks: List<EgoMarkStyle> = emptyList(),
        laneState: String? = null,
        laneBanner: String? = null,
        smoothed: List<SmoothedTrack>? = null,
        cutInIds: Set<Int> = emptySet(),
        cutInSeq: Long = cutInEventCount,
        virtualLane: com.fa26ai71.adas.marking.VirtualLane? = null,
        virtualAlpha: Float = 0f,
    ): OverlayState = OverlayState(
        lanes = lanes,
        tracks = tracks,
        leadId = leadId,
        leadHeld = leadHeld,
        state = state,
        speedKmh = speedKmh,
        speedSource = speedSource,
        requiredGapM = requiredGapM,
        rangeM = rangeM,
        marginM = marginM,
        ttcS = ttcS,
        showMetrics = showMetrics,
        showTraffic = showTraffic,
        fpsIn = fpsIn,
        fpsOut = fpsOut,
        detMs = detMs,
        laneMs = laneMs,
        totalP50 = totalP50,
        totalP95 = totalP95,
        thermal = thermalName(thermalStatus),
        batteryTempC = batteryTempC,
        batteryPct = batteryPct,
        throttle = lastDecision.reason,
        modelLabel = "yolov8s 320 $detectorPrecision + $activeLaneLabel",
        ortEp = ortEp,
        detectorPrecision = detectorPrecision,
        ortThreads = ortThreads,
        notice = notice,
        noticeError = noticeError,
        hudVisible = mode != Mode.HOME,
        srcW = srcW,
        srcH = srcH,
        fitCenter = mode == Mode.VIDEO || mode == Mode.PC_STREAM,
        egoMarks = egoMarks,
        laneState = laneState,
        laneBanner = laneBanner,
        smoothed = smoothed,
        cutInIds = cutInIds,
        cutInSeq = cutInSeq,
        virtualLane = virtualLane,
        virtualAlpha = virtualAlpha,
    )

    private fun videoReplaySpeedKmh(videoMs: Long?): Double? {
        if (videoMs == null) return null
        val sample = replayGps?.at(videoMs.toDouble())
        return if (sample != null) sample.speedMps * 3.6 else simSpeedKmh.toDouble()
    }

    private val replaySlot = ReplaySlot<Triple<Bitmap, Long, Long>>()
    private val pumpBusy = java.util.concurrent.atomic.AtomicBoolean(false)
    private val pipelineReplaced = java.util.concurrent.atomic.AtomicLong(0)

    /** Decoder-thread gate of replay_pipeline=on: convert only when the slot is empty and the FPS cap window opens in time. */
    private fun replayWant(): Boolean {
        if (lastDecision.action != ThermalAction.RUN) return replaySlot.isEmpty()
        val est = videoReplay?.convertEmaMs?.takeIf { !it.isNaN() } ?: 35.0
        return ReplayGate.want(SystemClock.elapsedRealtime(), lastInferAtMs, lastDecision.targetFps, est, replaySlot.isEmpty())
    }

    /** Runs slot frames on [analysisExecutor] one after another; re-checks the slot after releasing the pump (no lost frame). */
    private fun pumpReplay(stream: Boolean) {
        if (!pumpBusy.compareAndSet(false, true)) return
        analysisExecutor.execute {
            while (true) {
                while (true) {
                    val f = replaySlot.take() ?: break
                    try {
                        PerfStages.time("frame") { processFrame(f.first, f.second, f.third, stream, skipCap = true) }
                    } catch (t: Throwable) {
                        Log.e("AdasProto", "video processFrame (pipeline)", t)
                    }
                }
                pumpBusy.set(false)
                if (replaySlot.isEmpty() || !pumpBusy.compareAndSet(false, true)) break
            }
        }
    }

    private fun processFrame(bitmap: Bitmap, tNs: Long, videoMs: Long?, stream: Boolean, skipCap: Boolean = false) {
        fpsInCount++
        updateFps()
        // Video replay without gps.csv: SIM slider drives speed (also when inference is skipped).
        if (videoMs != null) {
            val sample = replayGps?.at(videoMs.toDouble())
            if (sample != null) {
                pipeline?.onGps(sample.speedMps, sample.speedAccMps, tNs, source = "GPS")
                lastSpeedSource = "GPS"
            } else {
                pipeline?.setSimSpeed(simSpeedKmh.toDouble(), tNs)
                lastSpeedSource = "SIM"
            }
            feedRoad(pipeline, videoMs)
        }
        if (lastDecision.action == ThermalAction.STOP) {
            runOnUiThread {
                showCooling("thermal/battery stop: ${lastDecision.reason}")
                overlay.state = metricsOverlay(bitmap.width, bitmap.height, notice = lastDecision.reason, noticeError = true)
            }
            return
        }
        if (stream) {
            val jpeg = encodeJpeg(bitmap, 960, 80)
            streamSender?.offerFrame(jpeg, frameId.incrementAndGet(), bitmap.width, bitmap.height, tNs)
            flushSensors(tNs, videoMs)
            val st = streamSender?.stats()
            runOnUiThread {
                streamStatus.text = if (st == null) {
                    "stream off | ${streamGpsStatusLabel()}"
                } else {
                    "conn=${st.connected} fps=%.1f drop=%d | %s".format(
                        st.sentFps, st.dropped, streamGpsStatusLabel(),
                    )
                }
                if (mode == Mode.STREAM) {
                    overlay.state = metricsOverlay(bitmap.width, bitmap.height)
                }
            }
            if (mode == Mode.STREAM) return
        }
        if (lastDecision.action == ThermalAction.PAUSE_INFERENCE) {
            runOnUiThread {
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = "Inference paused (thermal SEVERE)",
                    noticeError = true,
                    speedKmh = videoReplaySpeedKmh(videoMs),
                    speedSource = lastSpeedSource,
                )
            }
            return
        }
        // amendment 9: fps_cap limits the thermal policy's cap (0 = policy cap only, bit-identical to before)
        val fpsCap = fpsConfig.effectiveCapFps(lastDecision.targetFps)
        if (fpsCap > 0.0 && !skipCap) {
            val minGapMs = (1000.0 / fpsCap)
            val nowMs = SystemClock.elapsedRealtime()
            if (nowMs - lastInferAtMs < minGapMs) {
                runOnUiThread {
                    // addendum_80e: live camera keeps the whole last overlay (banner, status, wheel paths); rebuilding it wiped them
                    if (fieldUi) {
                        if (FieldUiMode.paintsFrame(headless != null, mode == Mode.VIDEO)) overlay.replayBackground = bitmap
                        overlay.state = overlay.state.copy(
                            laneBanner = if (SystemClock.elapsedRealtime() <= laneBannerUntilMs) laneBannerText else null,
                        )
                        return@runOnUiThread
                    }
                    if (mode == Mode.VIDEO || mode == Mode.PC_STREAM || (mode == Mode.STREAM && streamSourceIsVideo)) {
                        overlay.replayBackground = bitmap
                    }
                    overlay.state = metricsOverlay(
                        bitmap.width, bitmap.height,
                        speedKmh = videoReplaySpeedKmh(videoMs) ?: overlay.state.speedKmh,
                        speedSource = lastSpeedSource ?: overlay.state.speedSource,
                        state = overlay.state.state,
                        tracks = overlay.state.tracks,
                        lanes = overlay.state.lanes,
                        leadId = overlay.state.leadId,
                        leadHeld = overlay.state.leadHeld,
                        requiredGapM = overlay.state.requiredGapM,
                        rangeM = overlay.state.rangeM,
                        marginM = overlay.state.marginM,
                        ttcS = overlay.state.ttcS,
                        // keep the last lane-marking / lane-event overlay between inferred frames
                        egoMarks = overlay.state.egoMarks,
                        laneState = overlay.state.laneState,
                        laneBanner = if (SystemClock.elapsedRealtime() <= laneBannerUntilMs) laneBannerText else null,
                        // lane_virtual: keep the corridor between inferred frames, like the lanes above
                        virtualLane = overlay.state.virtualLane,
                        virtualAlpha = overlay.state.virtualAlpha,
                    )
                }
                return
            }
        }
        if (modelsLoading) {
            val sec = ((SystemClock.elapsedRealtime() - loadStartedAt) / 1000L).toInt()
            runOnUiThread {
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = "Loading models… ($sec s)",
                    speedKmh = videoReplaySpeedKmh(videoMs),
                    speedSource = lastSpeedSource,
                )
            }
            return
        }
        val fail = modelsFailedReason
        if (fail != null) {
            runOnUiThread {
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = fail,
                    noticeError = true,
                    speedKmh = videoReplaySpeedKmh(videoMs),
                    speedSource = lastSpeedSource,
                )
            }
            return
        }
        if (!inferBusy.compareAndSet(false, true)) {
            droppedFrames.incrementAndGet()
            val speedKmh = if (videoMs != null) {
                pipeline?.fusedSpeedMps()?.times(3.6) ?: simSpeedKmh.toDouble()
            } else null
            val speedSrc = if (videoMs != null) lastSpeedSource else lastSpeedSource
            runOnUiThread {
                if (fieldUi) {     // addendum_80e / 80h: keep the last overlay
                    if (FieldUiMode.paintsFrame(headless != null, mode == Mode.VIDEO)) overlay.replayBackground = bitmap
                    return@runOnUiThread
                }
                overlay.replayBackground = if (mode == Mode.VIDEO || (mode == Mode.STREAM && streamSourceIsVideo)) {
                    bitmap
                } else {
                    overlay.replayBackground
                }
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = overlay.state.notice,
                    noticeError = overlay.state.noticeError,
                    speedKmh = speedKmh ?: overlay.state.speedKmh,
                    speedSource = speedSrc ?: overlay.state.speedSource,
                    state = overlay.state.state,
                )
            }
            return
        }
        val pipe = pipeline
        if (pipe == null) {
            inferBusy.set(false)
            runOnUiThread {
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = "Pipeline not ready",
                    noticeError = true,
                )
            }
            return
        }
        try {
            if (videoMs == null && demoSpeedCamera && (mode == Mode.CAMERA || mode == Mode.PC_STREAM)) {
                pipe.setDemoSpeed(true, simSpeedKmh.toDouble())
            }
            lastInferAtMs = SystemClock.elapsedRealtime()
            laneFrameCounter++
            // headless lane=off: object-only FPS measurement (lane is measured separately)
            // async lane = default (phone_thermal_policy_v2.md: T1-T3 PASS); headless lane_mode=sync keeps the old path
            val asyncLane = (headless?.laneMode ?: "async") == "async"
            val runLane = !asyncLane && headless?.laneOff != true && laneFrameCounter % lastDecision.laneEveryNth == 0
            val profile = cameraProfileBase?.scaledToFrame(bitmap.width, bitmap.height)
            if (asyncLane) {
                // lane thread owns the lane state; laneEveryNth stays the minimum spacing between lane submits
                if (headless?.laneOff != true && laneFrameCounter - laneSubmittedAt >= lastDecision.laneEveryNth &&
                    laneInFlight.compareAndSet(false, true)
                ) {
                    laneSubmittedAt = laneFrameCounter
                    // full frame (marking reads pixels outside the lane crop) into a reused buffer; draw = exact ARGB copy
                    val copy = PerfStages.time("lane_copy") { laneFramePool.copyOf(bitmap) }
                    val tSubmit = System.nanoTime()
                    laneExecutor.execute {
                        PerfStages.record("lane_queue", (System.nanoTime() - tSubmit) / 1e6)
                        try {
                            profile?.let { pipe.updateLaneCameraProfile(it) }
                            pipe.produceLane(copy, tNs, videoMs)
                        } catch (t: Throwable) {
                            Log.e("AdasProto", "produceLane", t)
                        } finally {
                            laneFramePool.release(copy)
                            laneInFlight.set(false)
                        }
                    }
                }
            } else {
                profile?.let { pipe.updateLaneCameraProfile(it) }
            }
            val liveCamera = headless == null && mode == Mode.CAMERA
            pipe.liveSpeedGuard = liveCamera
            pipe.cameraOptics = if (liveCamera) cameraOptics else null
            if (liveCamera && liveFrames == 0) {
                runLogger?.event(
                    tNs, "camera_optics",
                    "device=${android.os.Build.MODEL} fx_active_px=${cameraOptics?.fxActivePx ?: ""} " +
                        "active=${cameraOptics?.activeW ?: ""}x${cameraOptics?.activeH ?: ""} " +
                        "fy=${fyOverride ?: cameraOptics?.fyFor(bitmap.width, bitmap.height) ?: RangeSizePrior.fyForFrameWidth(bitmap.width)} " +
                        "source=${if (fyOverride != null) "manual" else if (cameraOptics?.fyFor(bitmap.width, bitmap.height) != null) "device" else "a73"}",
                )
            }
            val out = pipe.process(bitmap, tNs, runLane, videoMs)
            if (!stream) frameId.incrementAndGet()
            lastDetMs = out.detMs
            lastLaneMs = out.laneMs
            totalMsHist.addLast(out.totalMs)
            while (totalMsHist.size > 100) totalMsHist.removeFirst()
            fpsOutCount++
            if (loggedFrames < 5) {
                loggedFrames++
                Log.i(
                    "AdasProto",
                    "frame#$loggedFrames detMs=${out.detMs} laneMs=${out.laneMs} totalMs=${out.totalMs} nTracks=${out.tracks.size} nLanes=${out.lanes.size}",
                )
            }
            if (out.assessment.state != lastStateLogged) {
                runLogger?.event(tNs, "state", out.assessment.state)
                lastStateLogged = out.assessment.state
            }
            val le = out.laneEvents
            val mk = out.marking
            val markLeft = LaneEventsGeom.markingLabel(mk?.left?.voted)
            val markRight = LaneEventsGeom.markingLabel(mk?.right?.voted)
            val laneEventKinds = le?.events?.joinToString("|") { it.kind }.orEmpty()
            // async: lane events belong to the frame the lane result was computed on (lane_source=hud: computed per frame, at this frame)
            val evTNs = if (headless?.laneMode == "async" && fpsConfig.laneSource != LaneSource.HUD && out.laneSrcTNs >= 0) out.laneSrcTNs else tNs
            if (le != null && le.heldState != lastLaneStateLogged) {
                runLogger?.event(evTNs, "lane_state", le.heldState ?: "")
                lastLaneStateLogged = le.heldState
                val hs = le.heldState
                if (hs != null && (hs.startsWith("NEAR_") || hs.startsWith("CROSSING_"))) {
                    laneBannerText = hs
                    laneBannerUntilMs = SystemClock.elapsedRealtime() + (LaneEventsGeom.BANNER_S * 1000).toLong()
                }
            }
            le?.events?.forEach { ev ->
                runLogger?.event(evTNs, "lane_event", "${ev.kind};${ev.side};${ev.severity}")
                laneBannerText = ev.kind
                laneBannerUntilMs = SystemClock.elapsedRealtime() + (LaneEventsGeom.BANNER_S * 1000).toLong()
            }
            val bannerNow = if (SystemClock.elapsedRealtime() <= laneBannerUntilMs) laneBannerText else null
            runLogger?.metric(
                listOf(
                    tNs, frameId.get(), out.detMs, out.laneMs, out.totalMs,
                    out.speedMps ?: "", out.lead?.rangeM ?: "", out.assessment.state, out.ttcS ?: "",
                    out.vtLabel ?: "", out.vtConf ?: "", out.vtMs,
                    markLeft, markRight,
                    le?.marginLeftM ?: "", le?.marginRightM ?: "",
                    le?.heldState ?: "", laneEventKinds,
                    out.markMs, out.laneEventsMs,
                    videoMs ?: "", out.laneSeq, if (out.laneSrcTNs >= 0) out.laneSrcTNs else "",
                    if (out.laneSrcTNs >= 0) "%.1f".format(java.util.Locale.US, (tNs - out.laneSrcTNs) / 1e6) else "",
                    lastDecision.laneEveryNth, headless?.laneModel ?: activeLaneLabel, droppedFrames.get(),
                    PerfStages.csvRow(),
                ).joinToString(","),
            )
            laneLog?.row(out.laneSeq) {
                LanesCsv.rowVp(out.laneSeq, out.laneVideoMs, bitmap.width, bitmap.height, out.lanes, out.vpX, out.vpY)
            }
            runLogger?.let { lg ->
                val stageTtc = runConfig.ttc != "app"
                lg.trackRows(out.tracks.mapIndexed { i, tr ->
                    TracksCsv.row(tNs, frameId.get(), videoMs, tr, out.depth.getOrNull(i), out.ttcS, tr.id == out.lead?.id, stageTtc,
                        stageGated = fpsConfig.ttcGateOn40, onsetBlocked = out.leadOnsetBlocked)
                })
            }
            // amendment 77 (two_tier on): N* of the lead, naive.csv (tracks.csv is unchanged)
            out.naive?.let { n -> out.lead?.let { l -> runLogger?.naiveRow(NaiveShadow.csvRow(tNs, videoMs, l.id, n)) } }
            // amendment 5 (EV): warning onset / end of the lead, the level of the lead's tracks.csv row
            run {
                val leadId = out.lead?.id
                val leadIdx = if (leadId == null) -1 else out.tracks.indexOfFirst { it.id == leadId }
                val level = if (out.leadOnsetBlocked) 0 else WarningEvents.leadLevel(
                    leadIdx >= 0, runConfig.ttc != "app", out.depth.getOrNull(leadIdx)?.level, out.ttcS,
                    stageGated = fpsConfig.ttcGateOn40,
                )
                out.s9Block?.let { b -> WarningEvents.s9BlockRow(tNs, b).let { runLogger?.event(it.tNs, it.kind, it.detail) } }
                out.s12Block?.let { b -> WarningEvents.s12BlockRow(tNs, b).let { runLogger?.event(it.tNs, it.kind, it.detail) } }
                warningEvents.update(tNs, level, leadId, out.ttcS, out.lead?.rangeM)?.let { runLogger?.event(it.tNs, it.kind, it.detail) }
                // prototype_v2_alerts: the same level as alert tiers (presentation only; nothing above changes)
                if (alertsActive) {
                    val tS = videoMs?.let { it / 1000.0 } ?: (tNs / 1e9)
                    val tg = tailgateTier.update(tS, if (leadIdx >= 0) out.depth.getOrNull(leadIdx)?.v2mM else null, out.speedMps)
                    val ao = alertTiers.update(tS, level, tg, out.speedMps)
                    // amendment 77 (two_tier=visual): the drawn tier may come from N*; sounds / chimes / events stay on `level`
                    val shown = NaiveShadow.displayLevel(level, out.naive, fpsConfig.twoTier == "visual")
                    alertFromNaive = shown > level
                    alertTier = if (alertFromNaive) (if (shown >= 2) AlertTiers.Tier.IMMINENT else AlertTiers.Tier.ADVISORY) else ao.tier
                    // addendum_80d: continuous alarm (live camera); it replaces the single burst and the chime while it is on
                    var alarm = FieldAlarm.Out(false)
                    if (fieldUi && fieldRules && continuousAlarm) {
                        alarm = fieldAlarm.update(tS, level, out.lead?.rangeM,
                            FieldAlarm.centralBoxFrac(out.tracks, bitmap.width, bitmap.height), out.speedMps)
                        if (alarm.beep) alertSounds?.imminentStart()
                        if (alarm.ended) alertSounds?.imminentStop()
                        val d = "reason=${alarm.reason ?: ""} level=$level range_m=${out.lead?.rangeM ?: ""} speed_mps=${out.speedMps ?: ""} " +
                            "sound=${alertSounds?.enabled == true}"
                        if (alarm.started) runLogger?.event(tNs, "alarm_on", d)
                        if (alarm.ended) runLogger?.event(tNs, "alarm_off", d)
                    }
                    liveAlarmNear = alarm.active && alarm.reason == "near"
                    // addendum_80f: level 1 from the safe distance or the app's level 1, while moving
                    var gap = GapWarning.Out(false)
                    if (fieldUi && fieldRules && safeGapWarning) {
                        val a = out.assessment
                        gap = gapWarning.update(tS, a.state == "TOO_CLOSE", level == 1, out.speedMps, alarm.active)
                        if (gap.chime) alertSounds?.advisory()
                        if (gap.gapStarted || gap.gapEnded) {
                            runLogger?.event(
                                tNs, if (gap.gapStarted) "gap_on" else "gap_off",
                                "range_m=${a.rangeM ?: ""} required_m=${a.requiredGapM ?: ""} speed_mps=${out.speedMps ?: ""} " +
                                    "rule=${a.ruleId} sound=${gap.chime && alertSounds?.enabled == true}",
                            )
                        }
                    }
                    if (fieldUi) {
                        val raw = when {
                            alarm.active -> AlertTiers.Tier.IMMINENT
                            gap.active && BannerHold.rank(alertTier) < BannerHold.rank(AlertTiers.Tier.ADVISORY) -> AlertTiers.Tier.ADVISORY
                            else -> alertTier
                        }
                        // addendum_80m: field_rules=false scenarios: no hold, and the distance at the onset of the tier
                        val held = (if (fieldRules) bannerHold else bannerNoHold).update(tS, raw, out.ttcS)
                        val onsetRange = bannerOnsetRange.update(held.tier, out.lead?.rangeM)
                        alertTier = held.tier
                        liveBannerTtc = held.ttcS
                        val words = when (held.tier) {
                            AlertTiers.Tier.IMMINENT -> FieldText.imminent(out.ttcS, onsetRange)   // addendum_80o: onset distance for every replay
                            AlertTiers.Tier.ADVISORY -> FieldText.advisory(
                                level == 1, out.ttcS, gap.gap, out.assessment.rangeM, out.assessment.requiredGapM, out.assessment.ruleId,
                            )
                            else -> null
                        }
                        if (held.tier != bannerTextTier) {
                            bannerTextTier = held.tier
                            bannerText.reset()
                            liveWords = null
                        }
                        if (words != null) liveWords = bannerText.update(tS, words)
                    }
                    for (e in ao.events) {
                        when (e) {
                            // addendum_b: held >= 0.5 s and > 15 km/h; the continuous alarm plays instead when it is in use
                            AlertTiers.Event.IMMINENT_SOUND -> if (!(fieldUi && fieldRules && continuousAlarm)) alertSounds?.imminentStart()
                            AlertTiers.Event.IMMINENT_ON, AlertTiers.Event.IMMINENT_OFF -> Unit  // shown; the burst plays out (no chopped beeps)
                            // live with the level 1 setting on: GapWarning decides the chime
                            AlertTiers.Event.ADVISORY_ON -> if (ao.chime && !alarm.active && !(fieldUi && fieldRules && safeGapWarning)) alertSounds?.advisory()
                            AlertTiers.Event.TAILGATE_ON -> Unit
                        }
                        runLogger?.event(tNs, "alert_" + e.name.lowercase(),
                            "tier=${ao.tier} level=$level ttc_s=${out.ttcS ?: ""} range_m=${out.lead?.rangeM ?: ""} chime=${ao.chime} " +
                                "imminent_sound=${ao.imminentSound} " +
                                "sound=${alertSounds?.enabled == true}")
                    }
                }
            }
            if (headless == null && mode == Mode.CAMERA && tNs - lastFieldNs >= 1_000_000_000L) {
                lastFieldNs = tNs
                val start = videoStartNs
                val rec = if (start > 0L) (tNs - start) / 1_000_000_000L else null
                val fix = lastGpsNs
                val age = if (fix > 0L) (tNs - fix) / 1e9 else null
                val free = runLogger?.dir?.usableSpace ?: 0L
                fieldStatus = FieldCheck.status(rec?.coerceAtLeast(0L), age?.coerceAtLeast(0.0), free, batteryTempC, demoSpeedCamera)
                fieldAlert = demoSpeedCamera ||
                    FieldCheck.statusAlert(prefs().getBoolean(PREF_RECORD_VIDEO, true), rec, age, free, batteryTempC)
            }
            // analysis_frame.jpg: one frame of every live run, to measure the focal length of this stream on a target of known size
            if (headless == null && mode == Mode.CAMERA && ++liveFrames == ANALYSIS_FRAME_AT) {
                runCatching {
                    runLogger?.let { lg -> File(lg.dir, "analysis_frame.jpg").outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 92, it) } }
                }.onFailure { Log.w("AdasProto", "analysis frame", it) }
            }
            // calib.csv: the online camera height estimate and its inputs, about once per second (logging only)
            if (tNs - lastCalibLogNs >= 1_000_000_000L) {
                pipe.onlineCalibSnapshot()?.let { c ->
                    lastCalibLogNs = tNs
                    runLogger?.calibRow(
                        listOf(
                            tNs, videoMs ?: "", c.pairFrames, c.row ?: "", c.v0 ?: "", c.widthPx ?: "", c.laneWidthM, c.camH ?: "",
                            if (headless == null) cameraHeightM else "", bitmap.width, bitmap.height,
                        ).joinToString(","),
                    )
                }
            }
            // amendment 80: a road user on the right-wheel path (presentation and its own beep; no level, lead or log column changes)
            var rightPathHud: RightPathHud? = null
            if (rightPathOn) {
                val stored = rightPathCal?.scaledTo(bitmap.width, bitmap.height)
                val pathTs = videoMs?.let { it / 1000.0 } ?: (tNs / 1e9)
                // addendum_80b: parallel to the current lane when its lines are usable
                val cal = stored?.let { if (rightPathFollowsLane) rightPathHeading.update(pathTs, it, out.lanes) else it }
                if (cal == null) {
                    rightPathHud = RightPathHud(null, false, null)
                } else if (!fieldRules) {
                    // addendum_80l: drawn only; no right-path warning, beep or event
                    rightPathHud = RightPathHud(cal, false, null, assumed = rightPathAssumed)
                } else {
                    val r = rightPathWarning.update(
                        pathTs, RightPathGeom.nearest(cal, out.tracks), out.speedMps,
                        alertTier == AlertTiers.Tier.IMMINENT,
                    )
                    rightPathHud = RightPathHud(
                        cal, r.active, out.tracks.firstOrNull { it.id == r.track?.id }?.box,
                        assumed = rightPathAssumed,
                    )
                    if (r.sound) alertSounds?.rightPath()
                    val detail = "track=${r.track?.id ?: ""} class=${r.track?.box?.className ?: ""} range_m=${r.track?.rangeM ?: ""} " +
                        "speed_mps=${out.speedMps ?: ""} video_ms=${videoMs ?: ""} sound=${alertSounds?.enabled == true} " +
                        "path=${if (rightPathFollowsLane && rightPathHeading.followsLane) "lane" else "calib"} vp_x=${cal.vpX}"
                    if (r.started) runLogger?.event(tNs, "right_path_on", detail)
                    if (r.sound) runLogger?.event(tNs, "right_path_sound", detail)
                    if (r.ended) runLogger?.event(tNs, "right_path_off", detail)
                }
            }
            // amendment 5 (CI): one events.csv row (kind "cutin") per cut-in warning that started on this frame
            for (ev in out.cutInEvents) {
                WarningEvents.cutInRow(tNs, ev).let { runLogger?.event(it.tNs, it.kind, it.detail) }
                cutInEventCount++
            }
            val sorted = totalMsHist.sorted()
            lastSpeedSource = out.speedSource
            if (out.laneModel.isNotBlank() && out.laneModel != "none") {
                activeLaneLabel = out.laneModel
            }
            val egoMarks = buildEgoMarks(out)
            // box_smooth=on: display-only filter on the tracker boxes (the logged tracks, lead and TTC above stay the raw ones)
            val smoothedBoxes = if (fpsConfig.boxSmoothOn) boxSmoother.update(out.tracks, videoMs?.let { it / 1000.0 } ?: (tNs / 1e9)) else null
            val ov = metricsOverlay(
                srcW = bitmap.width,
                srcH = bitmap.height,
                tracks = out.tracks,
                smoothed = smoothedBoxes,
                lanes = if (fpsConfig.laneHudSmoothOn) out.hudSmoothLanes else if (fpsConfig.hudInterpolation) out.hudLanes else out.lanes,
                leadId = out.lead?.id,
                leadHeld = out.leadHeld,
                state = out.assessment.state,
                speedKmh = out.speedMps?.times(3.6),
                speedSource = out.speedSource,
                requiredGapM = out.assessment.requiredGapM,
                rangeM = out.assessment.rangeM,
                marginM = out.assessment.marginM,
                ttcS = out.ttcS,
                detMs = out.detMs,
                laneMs = out.laneMs,
                totalP50 = percentile(sorted, 0.50),
                totalP95 = percentile(sorted, 0.95),
                egoMarks = egoMarks,
                laneState = le?.heldState,
                laneBanner = bannerNow,
                cutInIds = out.cutIns.toSet(),
                virtualLane = out.virtualLane,
                virtualAlpha = out.virtualAlpha,
            )
            val ovA = if (alertsActive) ov.copy(alertTier = alertTier.name, alertTtcS = if (alertFromNaive) out.naive?.ttcS else out.ttcS,
                alertRangeM = out.lead?.rangeM) else ov
            val ovS = if (fieldUi) {
                ovA.copy(
                    alertSteady = true, alertNear = liveAlarmNear, alertTtcS = if (alertsActive) liveBannerTtc else ovA.alertTtcS,
                    alertText = if (alertsActive) liveWords else null,
                    state = gapHold.update(videoMs?.let { it / 1000.0 } ?: (tNs / 1e9), ovA.state),
                )
            } else {
                ovA
            }
            val ovR = if (rightPathHud != null) ovS.copy(rightPath = rightPathHud) else ovS
            val ovF = if (fieldStatus != null) ovR.copy(fieldStatus = fieldStatus, fieldAlert = fieldAlert) else ovR
            runOnUiThread { overlay.state = ovF }
        } catch (t: Throwable) {
            Log.e("AdasProto", "processFrame", t)
            runOnUiThread {
                overlay.state = metricsOverlay(
                    bitmap.width, bitmap.height,
                    notice = "Infer: ${t.message}",
                    noticeError = true,
                )
            }
        } finally {
            inferBusy.set(false)
        }
    }

    private fun encodeJpeg(bitmap: Bitmap, longest: Int, quality: Int): ByteArray {
        val scale = longest.toFloat() / maxOf(bitmap.width, bitmap.height)
        val w = (bitmap.width * scale).roundToInt().coerceAtLeast(1)
        val h = (bitmap.height * scale).roundToInt().coerceAtLeast(1)
        val scaled = if (w == bitmap.width) bitmap else Bitmap.createScaledBitmap(bitmap, w, h, true)
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, out)
        if (scaled !== bitmap) scaled.recycle()
        return out.toByteArray()
    }

    private fun percentile(sorted: List<Double>, p: Double): Double {
        if (sorted.isEmpty()) return 0.0
        val idx = ((sorted.size - 1) * p).roundToInt().coerceIn(0, sorted.lastIndex)
        return sorted[idx]
    }

    private fun updateFps() {
        val now = SystemClock.elapsedRealtime()
        if (now - fpsWindowStart >= 1000) {
            fpsIn = fpsInCount * 1000.0 / (now - fpsWindowStart)
            fpsOut = fpsOutCount * 1000.0 / (now - fpsWindowStart)
            fpsInCount = 0
            fpsOutCount = 0
            fpsWindowStart = now
        }
    }

    private fun thermalName(status: Int): String = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> "NONE"
        PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
        PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
        PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
        PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
        else -> "HOT$status"
    }

    private fun pollGuards() {
        val pm = powerManager ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            thermalStatus = pm.currentThermalStatus
        }
        val prev = lastDecision
        // app = ThermalPolicy.APP_DEFAULT_VERSION; app_v1 = previous policy; uncapped keeps the v1 SEVERE pause (phone_lane_fps_protocol_v1 semantics)
        // interactive runs (headless == null): AppDefaults.THERMAL_POLICY (app_v9, amendment 3)
        val policyVersion = when (val p = thermalPolicyId) {
            "app_v1", "uncapped" -> 1
            "app_v2", "app_v3", "app_v4", "app_v5", "app_v6", "app_v7", "app_v8", "app_v9", "app_v10" -> p.removePrefix("app_v").toInt()
            else -> ThermalPolicy.APP_DEFAULT_VERSION
        }
        // getThermalHeadroom is rate limited by the platform (NaN if polled faster than ~1/s): cache 1 s
        val tMs = SystemClock.elapsedRealtime()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && tMs - lastHeadroomMs >= 1000L) {
            lastHeadroomMs = tMs
            pm.getThermalHeadroom(10).let { if (!it.isNaN()) thermalHeadroom = it }
        }
        lastDecision = ThermalPolicy.decide(thermalStatus, batteryTempC, batteryPct, charging, policyVersion,
            thermalHeadroom, prev.laneEveryNth)
        // Headless FPS measurement: lift only the FPS caps of NONE / LIGHT / MODERATE; SEVERE (pause) and the hard STOP stay.
        if (headless?.thermalPolicy == "uncapped" && lastDecision.action == ThermalAction.RUN) {
            lastDecision = ThermalDecision(ThermalAction.RUN, 0.0, lastDecision.laneEveryNth.coerceAtMost(3), "uncapped_${lastDecision.reason}")
        }
        // app_fps_protocol_v1 amendment 1: fixed lane spacing (lane_every) replaces the policy's spacing; STOP / pause unchanged
        val laneEvery = fpsConfig.laneEvery
        if (laneEvery > 0 && lastDecision.action == ThermalAction.RUN) lastDecision = lastDecision.copy(laneEveryNth = laneEvery)
        // amendment 1g (F13): lane every ~3 m of travel from the fused ego speed; the policy's spacing still wins when larger
        if (laneEvery == FpsConfig.LANE_EVERY_SPEED && lastDecision.action == ThermalAction.RUN) {
            lastDecision = lastDecision.copy(laneEveryNth = LaneSchedule.withPolicy(
                lastDecision.laneEveryNth, pipeline?.fusedSpeedMps(), fpsOut, fpsConfig.laneEveryMax))
        }
        val nowMs = SystemClock.elapsedRealtime()
        // 1 Hz (phone_lane_release_protocol_v1 energy log; was 2 s)
        if (mode != Mode.HOME && nowMs - lastThermalLogMs >= 1000L) {
            lastThermalLogMs = nowMs
            val bm = getSystemService(BatteryManager::class.java)
            runLogger?.thermalRow(
                SystemClock.elapsedRealtimeNanos(),
                thermalName(thermalStatus),
                batteryTempC,
                batteryPct,
                lastDecision.targetFps,
                thermalHeadroom,
                lastDecision.laneEveryNth,
                currentUa = bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)?.takeIf { it != Int.MIN_VALUE },
                voltageMv = batteryVoltageMv.takeIf { it > 0 },
            )
        }
        if (lastDecision.action == ThermalAction.STOP && mode != Mode.HOME) {
            runOnUiThread { showCooling(lastDecision.reason) }
            stopCaptureOnly()
        } else if (prev.reason != lastDecision.reason) {
            runLogger?.event(SystemClock.elapsedRealtimeNanos(), "throttle", lastDecision.reason)
        }
    }

    private fun showCooling(detail: String) {
        cooling.visibility = View.VISIBLE
        coolingDetail.text = detail
    }

    private fun applyBatteryIntent(intent: Intent?) {
        if (intent == null) return
        val temp = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 250) / 10f
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, 100)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100).coerceAtLeast(1)
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_UNKNOWN)
        batteryTempC = temp
        batteryVoltageMv = intent.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)
        batteryPct = (level * 100) / scale
        usbPowered = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
        charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
    }

    private val batteryReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            applyBatteryIntent(intent)
        }
    }

    @SuppressLint("MissingPermission")
    private fun startSensors() {
        sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
            sensorManager?.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
        sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            sensorManager?.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
        try {
            locationManager?.requestLocationUpdates(
                LocationManager.GPS_PROVIDER, 1000L, 0f, locationListener, mainLooper,
            )
        } catch (_: Exception) {}
    }

    private fun stopSensors() {
        sensorManager?.unregisterListener(this)
        try { locationManager?.removeUpdates(locationListener) } catch (_: Exception) {}
    }

    private val locationListener = LocationListener { loc ->
        lastGps = loc
        // VIDEO / stream-video use gps.csv; PC_STREAM uses GPS(PC) — never phone GPS.
        if (mode == Mode.VIDEO || mode == Mode.PC_STREAM ||
            (mode == Mode.STREAM && streamSourceIsVideo)
        ) {
            return@LocationListener
        }
        pipeline?.onGps(
            loc.speed.toDouble(),
            if (loc.hasSpeedAccuracy()) loc.speedAccuracyMetersPerSecond.toDouble() else null,
            SystemClock.elapsedRealtimeNanos(),
            source = "GPS",
        )
        if (activeOnsetGate == "s12") {
            // amendment 59: live S12 road match of the phone location (bearing / speed null when the fix has none)
            pipeline?.onRoadFix(loc.latitude, loc.longitude, if (loc.hasBearing()) loc.bearing.toDouble() else null, if (loc.hasSpeed()) loc.speed.toDouble() else null)
        }
        if (mode == Mode.CAMERA && headless == null) {
            val now = SystemClock.elapsedRealtimeNanos()
            lastGpsNs = now
            val road = pipeline?.roadMatchNow()
            val start = videoStartNs
            runLogger?.gpsRow(
                listOf(
                    now, if (start > 0L) (now - start) / 1_000_000L else "",
                    if (loc.hasSpeed()) loc.speed else "", if (loc.hasSpeedAccuracy()) loc.speedAccuracyMetersPerSecond else "",
                    loc.latitude, loc.longitude, if (loc.hasBearing()) loc.bearing else "", if (loc.hasAccuracy()) loc.accuracy else "",
                    road?.wayId ?: "", road?.divided ?: "", road?.distM?.takeIf { it.isFinite() } ?: "", videoFile,
                ).joinToString(","),
            )
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        val tNs = SystemClock.elapsedRealtimeNanos()
        val name = if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) "accel" else "gyro"
        val blockPhoneImu = mode == Mode.VIDEO || mode == Mode.PC_STREAM ||
            (mode == Mode.STREAM && streamSourceIsVideo)
        // Phone IMU must not feed Kalman in VIDEO / stream-video / PC_STREAM.
        if (event.sensor.type == Sensor.TYPE_ACCELEROMETER && !blockPhoneImu) {
            pipeline?.onAccel(event.values[0], event.values[1], event.values[2], tNs)
        }
        if (blockPhoneImu) return
        synchronized(imuLock) {
            imuBatch.put(
                JSONObject()
                    .put("t_ns", tNs)
                    .put("sensor", name)
                    .put("x", event.values[0].toDouble())
                    .put("y", event.values[1].toDouble())
                    .put("z", event.values[2].toDouble()),
            )
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    private fun flushSensors(tNs: Long, videoMs: Long? = null) {
        if (streamSourceIsVideo) {
            val csv = gpsCsv
            val gpsArr = if (csv != null && videoMs != null) {
                val emitted = StreamVideoGps.dueGps(csv.samples(), streamGpsEmitIndex, videoMs, tNs)
                streamGpsEmitIndex = emitted.nextIndex
                emitted.gps
            } else {
                JSONArray()
            }
            // Video source: CSV GPS (or none) + empty IMU — never live phone sensors.
            streamSender?.offerSensor(gpsArr, JSONArray(), tNs)
            return
        }
        val gpsArr = JSONArray()
        lastGps?.let { loc ->
            gpsArr.put(
                JSONObject()
                    .put("t_ns", tNs)
                    .put("speed_mps", loc.speed.toDouble())
                    .put(
                        "speed_acc_mps",
                        if (loc.hasSpeedAccuracy()) loc.speedAccuracyMetersPerSecond.toDouble()
                        else JSONObject.NULL,
                    )
                    .put("lat", loc.latitude)
                    .put("lon", loc.longitude)
                    .put("h_acc_m", if (loc.hasAccuracy()) loc.accuracy.toDouble() else JSONObject.NULL)
                    .put("bearing_deg", if (loc.hasBearing()) loc.bearing.toDouble() else JSONObject.NULL),
            )
        }
        val imu: JSONArray
        synchronized(imuLock) {
            imu = JSONArray()
            for (i in 0 until imuBatch.length()) imu.put(imuBatch.get(i))
            while (imuBatch.length() > 0) imuBatch.remove(0)
        }
        streamSender?.offerSensor(gpsArr, imu, tNs)
    }

    private fun screenshot() {
        val logger = runLogger ?: return
        val root = findViewById<View>(android.R.id.content)
        try {
            val bmp = Bitmap.createBitmap(root.width, root.height, Bitmap.Config.ARGB_8888)
            android.view.PixelCopy.request(window, bmp, { res ->
                if (res == android.view.PixelCopy.SUCCESS) {
                    File(logger.dir, "screenshot_${System.currentTimeMillis()}.png").outputStream().use {
                        bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                    }
                    Toast.makeText(this, "Saved screenshot", Toast.LENGTH_SHORT).show()
                }
            }, android.os.Handler(mainLooper))
        } catch (e: Exception) {
            Toast.makeText(this, "Screenshot failed: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun buildEgoMarks(out: PipelineOutput): List<EgoMarkStyle> {
        val le = out.laneEvents ?: return emptyList()
        val mk = out.marking
        val marks = ArrayList<EgoMarkStyle>(2)
        // the ego indices refer to the lanes the lane events were computed from (amendment 4, L3: the HUD lanes with lane_source=hud)
        val laneList = out.decisionLanes
        // lane_hud_smooth=on (amendment 5, HS): the marks are drawn on the smoothed lane that is the decision lane (matched by position),
        // the lane itself is not drawn twice; a decision lane without a smoothed counterpart keeps its own points
        val drawn = if (fpsConfig.laneHudSmoothOn) out.hudSmoothLanes else null
        fun side(idx: Int?, voted: com.fa26ai71.adas.marking.MarkDecision?) {
            if (idx == null || idx !in laneList.indices) return
            val pts = drawn?.let { d -> com.fa26ai71.adas.marking.LaneHudSmoother.matchIndex(laneList[idx], d)?.let { d[it] } } ?: laneList[idx]
            marks += EgoMarkStyle(
                points = pts,
                type = voted?.type,
                multiplicity = voted?.multiplicity,
                color = voted?.color,
            )
        }
        side(le.egoLeftIdx, mk?.left?.voted)
        side(le.egoRightIdx, mk?.right?.voted)
        return marks
    }

    private var cameraStopped = false

    private fun stopCaptureOnly() {
        if (mode == Mode.CAMERA && headless == null) {
            cameraStopped = true
            runLogger?.event(SystemClock.elapsedRealtimeNanos(), "camera_pause", "")
        }
        stopRecording()
        videoReplay?.stop(); videoReplay = null
        cameraProvider?.unbindAll()
        pcReceiver?.stop(); pcReceiver = null
    }

    private var depthParams: DepthTtcParams? = null
    private var d5Params: D5Params? = null

    // amendment 59 (onset_gate=s12): the OSM road table (assets osm_divided_hcm.bin, generated, may be absent) and the replay road timeline.
    // Replay (gps_csv with lat / lon / bearing_deg): the fixes are matched once per csv; live: every phone location is matched. Without the table
    // or without positions S12 never blocks.
    private var activeOnsetGate = "off"
    private var roadIdx: OsmRoadIndex? = null
    private var roadIdxTried = false
    private var roadTimelineCsv: GpsCsvSpeed? = null
    private var roadTimelinePipe: AdasPipeline? = null

    private fun roadIndex(): OsmRoadIndex? {
        if (!roadIdxTried) {
            roadIdxTried = true
            roadIdx = try { OsmRoadIndex.fromAssets(assets) } catch (e: Exception) { Log.w("AdasProto", "road table: ${e.message}"); null }
            Log.i("AdasProto", if (roadIdx == null) "S12: no road table (assets/${OsmRoadIndex.ASSET_BIN}), S12 never blocks" else "S12: road table ${roadIdx!!.wayCount} ways")
        }
        return roadIdx
    }

    /** S12 replay: the road match of the gps_csv fix nearest to [videoMs] goes to the pipeline (every frame, also the ones that skip inference). */
    private fun feedRoad(pipe: AdasPipeline?, videoMs: Long) {
        if (pipe == null || activeOnsetGate != "s12") return
        val csv = replayGps ?: return
        if (roadTimelineCsv !== csv || roadTimelinePipe !== pipe) {
            roadTimelineCsv = csv; roadTimelinePipe = pipe
            val idx = roadIndex()
            val fixes = csv.roadFixes()
            pipe.setRoadTimeline(if (idx == null || fixes.isEmpty()) null else OsmRoadIndex.matchAll(idx, fixes))
        }
        pipe.onRoadVideoMs(videoMs.toDouble())
    }
    /** summary.json next to metrics.csv (RunSummary); interactive runs also show it in the METRICS dialog. */
    private fun writeRunSummary(dir: File) {
        runCatching {
            val lane = LaneVariants.backendOf(clrnetRuntime) ?: if (headless?.laneOff == true) "off" else "ort_cpu"
            val sum = RunSummary.summarize(
                File(dir, "metrics.csv").takeIf { it.isFile }?.readText().orEmpty(),
                File(dir, "thermal.csv").takeIf { it.isFile }?.readText().orEmpty(),
                lane, headlessDetector?.backend ?: "ort_cpu",
            ).put("run_config", runConfig.toJson())
            File(dir, "summary.json").writeText(sum.toString(2))
            // addendum_80k: an empty run (a built-in scenario restarting the VIDEO mode before its first frame) shows no dialog
            if (headless == null && !isFinishing && sum.optInt("frames") > 0) {
                val txt = "frames ${sum.optInt("frames")}  fps(5-20min) ${sum.opt("fps_5_20min")}  fps ${"%.2f".format(sum.optDouble("fps_all"))}\n" +
                    "det p50/p95 ${sum.getJSONObject("det_ms").opt("p50")} / ${sum.getJSONObject("det_ms").opt("p95")} ms\n" +
                    "lane p50 ${sum.getJSONObject("lane_ms").opt("p50")} ms (${sum.opt("lane_backend")})  ego lane ${sum.opt("ego_lane_frac")}\n" +
                    "MODERATE at ${sum.opt("t_moderate_s")} s  SEVERE at ${sum.opt("t_severe_s")} s\n" +
                    "battery ${sum.opt("battery_pct_per_min")} %/min  temp max ${sum.opt("battery_temp_max_c")} C\n" +
                    "range=${runConfig.range} ttc=${runConfig.ttc}\n${dir.name}"
                runOnUiThread { android.app.AlertDialog.Builder(this).setTitle("Run METRICS").setMessage(txt).setPositiveButton("OK", null).show() }
            }
        }.onFailure { Log.w("AdasProto", "summary.json: ${it.message}") }
    }

    /**
     * amendment 6 (CAL): the calibration the pipeline uses. Headless: the `vl_cal` extra, else the stored one, resolved once in [parseHeadless]
     * (null = geometry). Interactive: the stored one, read again every time (the setup screen may have changed it).
     */
    private fun activeCalibration(): VirtualLaneCalibration.Result? =
        if (headless != null) headless?.vlCal else VirtualLaneCalStore.load(this)

    /** Installs the RunConfig depth/TTC stage on the pipeline (null stage = app RangeSizePrior + TtcEstimator only). */
    private fun applyDepthTtc() {
        val pipe = pipeline ?: return
        val rc = runConfig
        fpsConfig.let {
            pipe.detMode = it.detSchedule; pipe.detEvery = it.detEvery
            pipe.setLaneSmooth(it.laneSmooth, it.laneCurve == "on")
            pipe.setLaneSource(it.laneSource)
            pipe.setLaneRowFilter(it.laneRowfilterOn)
            pipe.setLaneOcclusion(it.laneOcclusionOn)
            pipe.setLeadDebounce(it.leadDebounceOn, it.leadDebounceBypassTtcS)
            pipe.setTtcGate(it.ttcGate)
            pipe.setCutIn(it.cutinOn)
            pipe.setLaneWindow(it.laneWindow)
            pipe.setLaneExistMargin(it.laneExistMargin)
            pipe.setLaneGrow(it.laneGrow)
            pipe.setLaneHudSmooth(it.laneHudSmoothOn)
            pipe.setLaneVp(it.laneVpFilterOn)
            pipe.setLaneVirtual(it.laneVirtualOn)
            pipe.setLeadExt(it.leadExt)
            pipe.setLeadHoldRecheck(it.leadHoldRecheck == "on")
            pipe.setTracker(it.tracker)
            pipe.setTwoTier(it.twoTier)
        }
        pipe.setVirtualCalibration(activeCalibration())
        pipe.setLeadGeo(rc.lead, rc.cx, rc.cy, rc.camH ?: if (headless == null) cameraHeightM else DepthTtcStage.A73_CAM_H_M)
        pipe.setOnsetGate(rc.onsetGate)
        activeOnsetGate = rc.onsetGate
        if (rc.onsetGate == "s12") pipe.setRoadIndex(roadIndex())
        if (rc.range == "app" && rc.ttc == "app") { pipe.setDepthTtc(null); return }
        val params = depthParams ?: DepthTtcParams.parse(assets.open(DepthTtcParams.ASSET).bufferedReader().use { it.readText() })
            .also { depthParams = it }
        val d5 = if (rc.range == "d5") d5Params ?: D5Params.load(assets).also { d5Params = it } else null
        pipe.setDepthTtc(DepthTtcStage(params, rc.range, rc.ttc, rc.fy, rc.cy, rc.camH ?: cameraHeightM.takeIf { headless == null }, rc.bumperM ?: bumperOffset, d5))
        Log.i("AdasProto", "depth/ttc stage range=${rc.range} ttc=${rc.ttc} fy=${rc.fy} cy=${rc.cy} camH=${rc.camH}")
    }

    private fun parseHeadless(i: Intent?): HeadlessStream? {
        val video = i?.getStringExtra("video")?.trim()?.ifEmpty { null } ?: return null
        val f = File(filesDir, video)
        require(f.isFile) { "headless video missing: ${f.absolutePath}" }
        // amendment 6 (CAL): vl_cal = the calibration json, overrides the stored one; an invalid json fails the run (fail closed)
        val vlExtra = i.getStringExtra("vl_cal")?.trim()?.ifEmpty { null }
        val vlExplicit = vlExtra?.let { VirtualLaneCalibration.Result.fromJson(it) }
        val vlStored = if (vlExplicit == null) VirtualLaneCalStore.load(this) else null
        val det = i.getStringExtra("det_model")?.trim()?.ifEmpty { null } ?: BenchExtras.DET_APP_DEFAULT
        require(det == BenchExtras.DET_DEFAULT || det == BenchExtras.DET_E5) { "unknown det_model $det" }
        return HeadlessStream(
            f, i.getIntExtra("duration_s", 600), det, i.getStringExtra("det_variant")?.trim().orEmpty(),
            i.getStringExtra("det_backend")?.trim()?.ifEmpty { null } ?: "gpu", i.getStringExtra("gpu_opts")?.trim()?.ifEmpty { null } ?: "tuned",
            i.getStringExtra("thermal_policy")?.trim()?.ifEmpty { null }?.also { require(it == "app" || it == "app_v1" || it == "app_v2" || it == "app_v3" || it == "app_v4" || it == "app_v5" || it == "app_v6" || it == "app_v7" || it == "app_v8" || it == "app_v9" || it == "app_v10" || it == "uncapped") { "thermal_policy $it" } } ?: "app",
            i.getStringExtra("lane")?.trim() == "off",
            laneMode = i.getStringExtra("lane_mode")?.trim()?.ifEmpty { null }
                ?.also { require(it == "sync" || it == "async") { "lane_mode $it" } } ?: "async",
            laneModel = i.getStringExtra("lane_model")?.trim()?.ifEmpty { null }
                ?.also { require(it in LaneVariants.ALL) { "lane_model $it" } } ?: PROTO_LANE_DEFAULT,
            laneThreads = i.getStringExtra("lane_threads")?.trim()?.ifEmpty { null }
                ?.also { require(it in LaneVariants.THREADS) { "lane_threads $it" } } ?: LANE_THREADS_DEFAULT,
            laneSpin = i.getStringExtra("lane_spin")?.trim() != "off",
            yuvPath = i.getStringExtra("yuv_path")?.trim()?.ifEmpty { null }
                ?.also { require(it == "direct" || it == "jpeg") { "yuv_path $it" } } ?: "direct",
            yuvCompare = i.getIntExtra("yuv_compare", 0).coerceIn(0, 500),
            runConfig = RunConfig.fromExtras(RUN_CONFIG_KEYS.associateWith { i.getStringExtra(it) }),
            replayPace = i.getStringExtra("replay_pace")?.trim()?.ifEmpty { null }
                ?.also { require(it == "realtime" || it == "every_frame") { "replay_pace $it" } } ?: "realtime",
            replayPipeline = when (val p = i.getStringExtra("replay_pipeline")?.trim()?.ifEmpty { null } ?: "off") {
                "on" -> true
                "off" -> false
                else -> throw IllegalArgumentException("replay_pipeline $p")
            },
            fps = FpsConfig.fromExtras(FpsConfig.KEYS.associateWith { i.getStringExtra(it) }),
            vlCal = vlExplicit ?: vlStored,
            vlCalSource = if (vlExplicit != null) "vl_cal" else if (vlStored != null) "stored" else "geometry",
            gpsCsv = i.getStringExtra("gps_csv")?.trim()?.ifEmpty { null }?.let { name ->
                File(filesDir, name).also { require(it.isFile) { "headless gps_csv missing: ${it.absolutePath}" } }
            },
            alerts = when (val a = i.getStringExtra("alerts")?.trim()?.ifEmpty { null } ?: "off") {
                "on" -> true
                "off" -> false
                else -> throw IllegalArgumentException("alerts $a")
            },
            rightPath = when (val a = i.getStringExtra("right_path")?.trim()?.ifEmpty { null } ?: "off") {
                "on" -> true
                "off" -> false
                else -> throw IllegalArgumentException("right_path $a")
            },
            demoCal = i.getStringExtra("demo_cal")?.trim()?.ifEmpty { null }?.let { VirtualLaneCalibration.Result.fromJson(it) },
            demoCalNote = i.getStringExtra("demo_cal_note")?.trim().orEmpty(),
        ).let { h -> if (i.getStringExtra("demo")?.trim() == "1") demoStream(h) else h }
    }

    /**
     * prototype_v2_alerts `demo=1`: the clip runs with the interactive app stack ([AppDefaults]: D-d, lane student, v2m / ekf_h / on40,
     * geo_hold, S12, thermal policy, schedule), alerts on, real-time pace, no loop, until the end of the clip.
     */
    private fun demoStream(h: HeadlessStream) = h.copy(
        durationS = maxOf(h.durationS, 3600), detModel = BenchExtras.DET_E5, detVariant = AppDefaults.DET_VARIANT, detBackend = "gpu",
        gpuOpts = "tuned", thermalPolicy = AppDefaults.THERMAL_POLICY, laneMode = "async", laneModel = AppDefaults.LANE_MODEL,
        runConfig = AppDefaults.interactiveRunConfig(), replayPace = "realtime", replayPipeline = false, fps = AppDefaults.interactiveFps(),
        alerts = true, demo = true,
    )

    /**
     * E5 TFLite detector. Headless runs follow their intent extras (`det_model` deployed keeps the yolov8s ONNX). The normal app on this
     * prototype branch uses [PROTO_DET_VARIANT] on the GPU (phone_fps_protocol_v1 choice); if that model cannot be opened it logs the
     * reason and falls back to the deployed yolov8s int8 320 ONNX (null).
     */
    private fun openE5Detector(): ObjectDetector? {
        val h = headless
        if ((h?.detModel ?: BenchExtras.DET_APP_DEFAULT) != BenchExtras.DET_E5) return null
        // interactive app (no headless extras): AppDefaults.DET_VARIANT (D-d); headless keeps PROTO_DET_VARIANT unless det_variant is passed
        val variant = h?.detVariant?.ifEmpty { null } ?: if (h == null) AppDefaults.DET_VARIANT else PROTO_DET_VARIANT
        return try {
            val asset = TfliteYoloDetector.variantAsset(TfliteYoloDetector.readVariants(this), variant)
            val file = when (val m = ProtoOrt.materialize(assets, asset, File(filesDir, "models"), "tflite")) {
                is ProtoOrt.Materialized.Ok -> m.file
                is ProtoOrt.Materialized.Failed -> error("E5 detector: ${m.unavailable.reasonCode} ${m.unavailable.detail}")
            }
            TfliteYoloDetector(
                file, classNames, useGpu = (h?.detBackend ?: "gpu") == "gpu", gpuTuned = (h?.gpuOpts ?: "tuned") == "tuned",
                gpuCacheDir = File(filesDir, "gpu_cache"),
                gpuBackend = h?.fps?.gpuBackend ?: "auto",
            ).also { headlessDetector = it; modelSha = asset.expectedSha256 ?: modelSha }
        } catch (t: Throwable) {
            if (h != null) throw t
            Log.w("AdasProto", "E5 detector $variant unavailable, using deployed yolov8s: ${t.message}")
            null
        }
    }

    /** Plays the clip through the full pipeline for durationS, then writes headless.json + DONE in the run log dir and exits. */
    private fun startHeadless(h: HeadlessStream) {
        startMode(Mode.VIDEO)
        startVideo(Uri.fromFile(h.video))
        headlessT0 = SystemClock.elapsedRealtime()
        android.os.Handler(mainLooper).postDelayed({ finishHeadless() }, h.durationS * 1000L)
    }

    private var headlessT0 = 0L
    private var headlessFinished = false

    /** Writes headless.json + DONE once (duration timer or, with replay_pace every_frame, end of clip) and exits. */
    private fun finishHeadless() {
        val h = headless ?: return
        if (headlessFinished) return
        headlessFinished = true
        run {
            val t0 = headlessT0
            val dir = runLogger?.dir
            videoReplay?.stop()
            if (dir != null) {
                File(dir, "headless.json").writeText(
                    h.toJson().put("detector_backend", headlessDetector?.backend ?: "ort_cpu")
                        .put("lane_backend", LaneVariants.backendOf(clrnetRuntime) ?: "ort_cpu")
                        .put("lane_htp_perf", (clrnetRuntime as? QnnLaneRuntime)?.perfModeUsed ?: "none")
                        .put("wall_s", (SystemClock.elapsedRealtime() - t0) / 1000.0)
                        .put("skipped_conversions", videoReplay?.skippedConversions ?: 0L)
                        .put("gpu_backend_fallback", headlessDetector?.gpuBackendFallback ?: false)
                        .put("pipeline_replaced", pipelineReplaced.get())
                        .put("convert_ema_ms", videoReplay?.convertEmaMs?.takeIf { !it.isNaN() } ?: JSONObject.NULL).toString(2),
                )
            }
            stopMode()
            dir?.let { File(it, "DONE").writeText("ok") }
            runCatching { headlessDetector?.close() }
            finish()
        }
    }

    private fun stopMode(keepHome: Boolean = true) {
        stopRecording()
        videoReplay?.stop(); videoReplay = null
        cameraProvider?.unbindAll()
        pcReceiver?.stop(); pcReceiver = null
        streamSender?.stop(); streamSender = null
        runLogger?.let { writeRunSummary(it.dir) }
        laneLog?.close(); laneLog = null
        runLogger?.close(); runLogger = null
        stopSensors()
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        preview.visibility = View.GONE
        videoView.visibility = View.GONE
        overlay.replayBackground = null
        simBar.visibility = View.GONE
        simLabel.visibility = View.GONE
        simButton.visibility = View.GONE
        alertSounds?.imminentStop()
        cooling.visibility = View.GONE
        controls.visibility = View.GONE
        mode = Mode.HOME
        if (keepHome) home.visibility = View.VISIBLE
        exitImmersive()
        overlay.state = OverlayState(
            hudVisible = false,
            batteryTempC = batteryTempC,
            batteryPct = batteryPct,
            notice = modelsFailedReason,
            noticeError = modelsFailedReason != null,
        )
    }

    override fun onResume() {
        super.onResume()
        // back from the setup screen: a new / reset calibration (interactive runs only; headless keeps the one it started with)
        if (headless == null) pipeline?.setVirtualCalibration(activeCalibration())
        // a live camera run that was left (call, lock screen, other app) comes back with a new video segment
        if (headless == null && mode == Mode.CAMERA && cameraStopped) {
            cameraStopped = false
            runLogger?.event(SystemClock.elapsedRealtimeNanos(), "camera_resume", "")
            startSensors()
            startCamera(stream = false)
        }
    }

    override fun onPause() {
        super.onPause()
        if (mode != Mode.HOME) stopCaptureOnly()
    }

    /** prototype_v2_alerts: interactive = settings; headless = sound with alerts=on / demo=1, tailgate off. */
    private fun applyAlertPrefs() {
        val h = headless
        alertSounds?.enabled = h?.alerts ?: prefs().getBoolean(PREF_ALERT_SOUND, true)
        alertSounds?.volume = prefs().getFloat(PREF_ALERT_VOLUME, 0.8f)
        alertTiers.tailgateEnabled = h == null && prefs().getBoolean(PREF_TAILGATE, false)
    }

    override fun onDestroy() {
        destroyed = true
        alertSounds?.imminentStop()
        alertSounds?.release()
        stopMode()
        thermalMonitor?.stop()
        runCatching { unregisterReceiver(batteryReceiver) }
        yoloSession?.close()
        runCatching { markingSession?.close() }
        markingSession = null
        markingRuntime = null
        laneRuntime = null
        analysisExecutor.shutdownNow()
        laneExecutor.shutdownNow()
        // review 2026-11-12: release the lane runtime's native session (HTP / GPU delegate) once the lane thread is stopped
        val lane = clrnetRuntime
        clrnetRuntime = null
        runCatching { laneExecutor.awaitTermination(500, java.util.concurrent.TimeUnit.MILLISECONDS) }
        (lane as? AutoCloseable)?.let { runCatching { it.close() } }
        loadExecutor.shutdownNow()
        guardExecutor.shutdownNow()
        super.onDestroy()
    }
}