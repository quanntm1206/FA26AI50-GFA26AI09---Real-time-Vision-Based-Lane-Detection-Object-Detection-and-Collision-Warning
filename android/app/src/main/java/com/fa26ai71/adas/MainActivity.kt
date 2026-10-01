package com.fa26ai71.adas

import android.Manifest
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.hardware.camera2.CameraCharacteristics
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.fa26ai71.adas.calibration.CalibrationProfile
import com.fa26ai71.adas.calibration.CalibrationValidation
import com.fa26ai71.adas.calibration.RuntimeCameraConfig
import com.fa26ai71.adas.core.QualitativeLaneMode
import com.fa26ai71.adas.inference.DeploymentModelManifest
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import com.fa26ai71.adas.inference.UfldLaneInferenceResult
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.runtime.CalibrationRuntimeState
import com.fa26ai71.adas.runtime.PipelineFreshnessGate
import com.fa26ai71.adas.runtime.LaneRuntimeTelemetry
import com.fa26ai71.adas.runtime.RuntimeReadiness
import com.fa26ai71.adas.runtime.RuntimeThermalState
import com.fa26ai71.adas.runtime.RuntimeUiState
import com.fa26ai71.adas.runtime.ThermalMonitor
import com.fa26ai71.adas.sensors.ImuMonitor
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import org.json.JSONObject

@ExperimentalCamera2Interop
class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var readinessBadge: TextView
    private lateinit var rangeValue: TextView
    private lateinit var ttcValue: TextView
    private lateinit var laneValue: TextView
    private lateinit var correctionValue: TextView
    private lateinit var systemStatus: TextView
    private lateinit var frameStatus: TextView
    private lateinit var calibrationButton: Button

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var imuMonitor: ImuMonitor
    private lateinit var thermalMonitor: ThermalMonitor
    private var cameraReady = false
    private var cameraId: String? = null
    private var analysisWidth: Int? = null
    private var analysisHeight: Int? = null
    private var analysisRotationDegrees: Int? = null
    private var analysisCropLeft: Int? = null
    private var analysisCropTop: Int? = null
    private var analysisCropRight: Int? = null
    private var analysisCropBottom: Int? = null
    private var cameraTimestampRealtime = false
    private var frameCount = 0L
    private var lastUiUpdateNs = 0L
    private var calibrationProfile: CalibrationProfile? = null
    @Volatile private var activityDestroyed = false
    @Volatile private var thermalState = RuntimeThermalState.NORMAL
    @Volatile private var modelManifestReasonCode: String? = "MODEL_MANIFEST_PENDING"
    @Volatile private var laneRuntime: UfldLaneRuntime? = null
    @Volatile private var latestLaneResult: UfldLaneInferenceResult? = null
    @Volatile private var laneInferenceReasonCode: String? = "LANE_INFERENCE_PENDING"
    private val modelSessionLock = Any()

    private var requiredModels: List<ModelAsset> = emptyList()
    @Volatile private var modelSessionResults: Map<String, ModelSessionOpenResult> = emptyMap()
    private val pipelineFreshnessGate = PipelineFreshnessGate(staleAfterNs = 300_000_000L)
    private val laneFreshnessGate = PipelineFreshnessGate(staleAfterNs = 300_000_000L)
    private val laneTelemetry = LaneRuntimeTelemetry()
    private var lastLaneInferenceNs = 0L
    private var laneInferenceCount = 0L
    private var cameraContractLogged = false

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            startCamera()
        } else {
            cameraReady = false
            refreshStatus("Camera permission denied")
        }
    }

    private val calibrationPicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            importCalibration(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)
        bindViews()

        cameraExecutor = Executors.newSingleThreadExecutor()
        imuMonitor = ImuMonitor(this)
        thermalMonitor = ThermalMonitor(this) { state ->
            thermalState = state
            refreshStatus("Thermal status updated")
        }
        calibrationButton.setOnClickListener {
            calibrationPicker.launch(arrayOf("application/json", "text/plain"))
        }
        requiredModels = loadDeploymentModels()
        modelSessionResults = requiredModels.associate { model ->
            model.id to ModelSessionOpenResult.Unavailable(
                reasonCode = "MODEL_SESSION_PENDING",
                detail = model.assetPath,
            )
        }
        loadStoredCalibration()
        initializeModelSessions()
        refreshStatus("Waiting for camera")

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        if (::imuMonitor.isInitialized) {
            imuMonitor.start()
        }
        if (::thermalMonitor.isInitialized) {
            thermalMonitor.start()
        }
    }

    override fun onPause() {
        if (::imuMonitor.isInitialized) {
            imuMonitor.stop()
        }
        if (::thermalMonitor.isInitialized) {
            thermalMonitor.stop()
        }
        super.onPause()
    }

    override fun onDestroy() {
        Log.i(LANE_TELEMETRY_TAG, laneTelemetry.summary(SystemClock.elapsedRealtimeNanos()).toJson())
        val sessionsToClose = synchronized(modelSessionLock) {
            activityDestroyed = true
            val sessions = modelSessionResults
            modelSessionResults = emptyMap()
            sessions
        }
        if (::cameraExecutor.isInitialized) {
            cameraExecutor.shutdownNow()
        }
        closeModelSessions(sessionsToClose)
        super.onDestroy()
    }

    private fun bindViews() {
        previewView = findViewById(R.id.preview_view)
        readinessBadge = findViewById(R.id.readiness_badge)
        rangeValue = findViewById(R.id.range_value)
        ttcValue = findViewById(R.id.ttc_value)
        laneValue = findViewById(R.id.lane_value)
        correctionValue = findViewById(R.id.correction_value)
        systemStatus = findViewById(R.id.system_status)
        frameStatus = findViewById(R.id.frame_status)
        calibrationButton = findViewById(R.id.calibration_button)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener(
            {
                try {
                    val provider = providerFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setResolutionSelector(
                            ResolutionSelector.Builder()
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        Size(1280, 720),
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                                    ),
                                )
                                .build(),
                        )
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also { useCase ->
                            useCase.setAnalyzer(cameraExecutor, ::analyzeFrame)
                        }

                    provider.unbindAll()
                    val camera = provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis,
                    )
                    val camera2Info = Camera2CameraInfo.from(camera.cameraInfo)
                    cameraId = camera2Info.cameraId
                    cameraTimestampRealtime = camera2Info.getCameraCharacteristic(
                        CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE,
                    ) == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
                    cameraReady = true
                    refreshStatus("Camera live")
                } catch (error: Exception) {
                    cameraReady = false
                    refreshStatus("Camera unavailable: ${error.javaClass.simpleName}")
                }
            },
            ContextCompat.getMainExecutor(this),
        )
    }

    private fun analyzeFrame(image: ImageProxy) {
        try {
            frameCount += 1
            analysisWidth = image.width
            analysisHeight = image.height
            analysisRotationDegrees = image.imageInfo.rotationDegrees
            analysisCropLeft = image.cropRect.left
            analysisCropTop = image.cropRect.top
            analysisCropRight = image.cropRect.right
            analysisCropBottom = image.cropRect.bottom
            val timestampNs = image.imageInfo.timestamp
            if (!cameraContractLogged && cameraId != null) {
                val contract = JSONObject()
                    .put("schema", "a73-camera-contract-v1")
                    .put("camera_id", cameraId)
                    .put("image_width", image.width)
                    .put("image_height", image.height)
                    .put("analysis_rotation_degrees", image.imageInfo.rotationDegrees)
                    .put("crop_left", image.cropRect.left)
                    .put("crop_top", image.cropRect.top)
                    .put("crop_right", image.cropRect.right)
                    .put("crop_bottom", image.cropRect.bottom)
                    .put("stabilization_mode", "OFF")
                    .put(
                        "timestamp_source",
                        if (cameraTimestampRealtime) "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME" else "UNKNOWN",
                    )
                Log.i(CAMERA_CONTRACT_TAG, contract.toString())
                cameraContractLogged = true
            }
            val nowNs = SystemClock.elapsedRealtimeNanos()
            val runtime = laneRuntime
            if (runtime != null && nowNs - lastLaneInferenceNs >= LANE_INFERENCE_PERIOD_NS) {
                lastLaneInferenceNs = nowNs
                try {
                    val bitmap = image.toBitmap()
                    val result = try {
                        runtime.run(bitmap, image.cropRect, image.imageInfo.rotationDegrees)
                    } finally {
                        bitmap.recycle()
                    }
                    latestLaneResult = result
                    laneInferenceReasonCode = null
                    val completedNs = SystemClock.elapsedRealtimeNanos()
                    laneFreshnessGate.record(completedNs, valid = true)
                    laneTelemetry.recordSuccess(
                        completedNs,
                        result.preprocessMs,
                        result.inferenceMs,
                        result.postprocessMs,
                        result.lanes.size,
                    )
                    laneInferenceCount += 1
                    if (laneInferenceCount % TELEMETRY_LOG_INTERVAL == 0L) {
                        Log.i(LANE_TELEMETRY_TAG, laneTelemetry.summary(completedNs).toJson())
                    }
                } catch (error: Exception) {
                    latestLaneResult = null
                    laneInferenceReasonCode = "LANE_INFERENCE_FAILED_${error.javaClass.simpleName.uppercase()}"
                    val failedNs = SystemClock.elapsedRealtimeNanos()
                    laneFreshnessGate.record(failedNs, valid = false)
                    laneTelemetry.recordFailure(failedNs, laneInferenceReasonCode!!)
                    Log.i(LANE_TELEMETRY_TAG, laneTelemetry.summary(failedNs).toJson())
                }
            }
            if (timestampNs - lastUiUpdateNs >= 500_000_000L) {
                lastUiUpdateNs = timestampNs
                runOnUiThread { refreshStatus("Camera live") }
            }
        } finally {
            image.close()
        }
    }

    private fun importCalibration(uri: Uri) {
        try {
            val source = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
                ?: error("Unable to open calibration profile")
            require(source.length <= MAX_CALIBRATION_CHARS) { "Calibration profile is too large" }
            val profile = CalibrationProfile.decodeStrict(source)
            calibrationProfile = profile
            File(filesDir, CALIBRATION_FILE).writeText(source)
            imuMonitor.captureMountReference()
            refreshStatus("Calibration imported")
        } catch (error: Exception) {
            calibrationProfile = null
            refreshStatus("Calibration rejected: ${error.javaClass.simpleName}")
        }
    }

    private fun loadStoredCalibration() {
        val file = File(filesDir, CALIBRATION_FILE)
        if (!file.isFile) {
            return
        }
        calibrationProfile = runCatching { CalibrationProfile.decodeStrict(file.readText()) }.getOrNull()
    }

    private fun calibrationValidation(): CalibrationValidation {
        val profile = calibrationProfile
            ?: return CalibrationValidation(false, listOf("CALIBRATION_PROFILE_MISSING"))
        val runtimeCameraId = cameraId
            ?: return CalibrationValidation(false, listOf("CAMERA_NOT_READY"))
        val width = analysisWidth
            ?: return CalibrationValidation(false, listOf("CAMERA_FRAME_SIZE_UNKNOWN"))
        val height = analysisHeight
            ?: return CalibrationValidation(false, listOf("CAMERA_FRAME_SIZE_UNKNOWN"))
        val rotationDegrees = analysisRotationDegrees
            ?: return CalibrationValidation(false, listOf("CAMERA_ROTATION_UNKNOWN"))
        val cropLeft = analysisCropLeft
            ?: return CalibrationValidation(false, listOf("CAMERA_CROP_UNKNOWN"))
        val cropTop = analysisCropTop
            ?: return CalibrationValidation(false, listOf("CAMERA_CROP_UNKNOWN"))
        val cropRight = analysisCropRight
            ?: return CalibrationValidation(false, listOf("CAMERA_CROP_UNKNOWN"))
        val cropBottom = analysisCropBottom
            ?: return CalibrationValidation(false, listOf("CAMERA_CROP_UNKNOWN"))
        if (imuMonitor.mountDelta() == null) {
            imuMonitor.captureMountReference()
        }
        val delta = imuMonitor.mountDelta()
        return profile.validateFor(
            RuntimeCameraConfig(
                cameraId = runtimeCameraId,
                imageWidth = width,
                imageHeight = height,
                mountPitchDeg = profile.cameraPitchDeg + (delta?.pitchDeg ?: 0.0),
                mountRollDeg = profile.cameraRollDeg + (delta?.rollDeg ?: 0.0),
                analysisRotationDegrees = rotationDegrees,
                stabilizationMode = "OFF",
                cropLeft = cropLeft,
                cropTop = cropTop,
                cropRight = cropRight,
                cropBottom = cropBottom,
            ),
        )
    }

    private fun refreshStatus(message: String) {
        val calibrationValidation = calibrationValidation()
        val calibrationState = when {
            !cameraReady || cameraId == null || analysisWidth == null || analysisHeight == null -> {
                CalibrationRuntimeState.UNKNOWN
            }
            calibrationValidation.valid -> CalibrationRuntimeState.VALID
            else -> CalibrationRuntimeState.INVALID
        }
        val modelReasons = modelSessionResults.values.mapNotNull { result ->
            (result as? ModelSessionOpenResult.Unavailable)?.reasonCode
        } + listOfNotNull(modelManifestReasonCode)
        val readiness = RuntimeReadiness.evaluate(
            cameraReady = cameraReady,
            calibrationState = calibrationState,
            detectorReady = modelSessionResults["detector"] is ModelSessionOpenResult.Ready,
            laneReady = modelSessionResults["lane"] is ModelSessionOpenResult.Ready,
            pipelineReady = pipelineFreshnessGate.isReady(SystemClock.elapsedRealtimeNanos()),
            thermalState = thermalState,
            additionalReasonCodes = calibrationValidation.reasonCodes + modelReasons,
        )

        val (badgeText, badgeColor) = when (readiness.uiState) {
            RuntimeUiState.READY -> R.string.runtime_ready to R.color.safety_lime
            RuntimeUiState.DEGRADED -> R.string.runtime_degraded to R.color.warning_amber
            RuntimeUiState.CALIBRATION_INVALID -> {
                R.string.runtime_calibration_invalid to R.color.calibration_red
            }
            RuntimeUiState.THERMAL_LIMITED -> R.string.runtime_thermal_limited to R.color.thermal_orange
        }
        readinessBadge.setText(badgeText)
        readinessBadge.backgroundTintList = ColorStateList.valueOf(
            ContextCompat.getColor(this, badgeColor),
        )
        readinessBadge.setTextColor(Color.BLACK)

        rangeValue.setText(R.string.unknown_range)
        ttcValue.setText(R.string.unknown_ttc)
        val laneResult = latestLaneResult
        val laneReady = laneFreshnessGate.isReady(SystemClock.elapsedRealtimeNanos())
        val qualitative = QualitativeLaneMode.fromObservation(
            laneCount = laneResult?.lanes?.size ?: 0,
            calibrationValid = calibrationValidation.valid,
            fresh = laneReady,
            timestampNs = SystemClock.elapsedRealtimeNanos(),
        )
        laneValue.text = if (qualitative.observationCode == "LOOKAHEAD_OBSERVED_UNVERIFIED") {
            getString(R.string.lookahead_lane_observed)
        } else {
            getString(R.string.no_lane_output)
        }
        correctionValue.setText(R.string.unknown_correction)

        val modelText = requiredModels.joinToString(" | ") { model ->
            val state = when (val result = modelSessionResults[model.id]) {
                is ModelSessionOpenResult.Ready -> "ready"
                is ModelSessionOpenResult.Unavailable -> result.reasonCode.lowercase()
                null -> "unknown"
            }
            "${model.id}:$state"
        }
        val calibrationText = when {
            calibrationProfile == null -> "calibration:not imported"
            calibrationValidation.valid -> "calibration:valid"
            else -> "calibration:invalid"
        }
        systemStatus.text = buildString {
            append(message)
            append('\n')
            append(modelText)
            append(" | ")
            append(calibrationText)
            append(" | imu:")
            append(imuMonitor.capabilities.attitudeSource.name.lowercase())
            if (readiness.reasonCodes.isNotEmpty()) {
                append('\n')
                append(readiness.reasonCodes.joinToString())
            }
            laneInferenceReasonCode?.let { reason ->
                append('\n')
                append(reason)
            }
        }
        frameStatus.text = buildString {
            append("frames=")
            append(frameCount)
            append(" | analysis=")
            append(analysisWidth?.toString() ?: "--")
            append('x')
            append(analysisHeight?.toString() ?: "--")
            append(" | camera-ts=")
            append(if (cameraTimestampRealtime) "realtime" else "unknown")
        }
    }

    private fun initializeModelSessions() {
        cameraExecutor.execute {
            val opened = requiredModels.associate { model ->
                model.id to OnnxSessionFactory.open(assets, model)
            }
            val previous = synchronized(modelSessionLock) {
                if (activityDestroyed) {
                    null
                } else {
                    val sessions = modelSessionResults
                    modelSessionResults = opened
                    val laneAsset = requiredModels.firstOrNull { it.id == "lane" }
                    val laneSession = (opened["lane"] as? ModelSessionOpenResult.Ready)?.session
                    laneRuntime = if (laneAsset?.modelType == "ufld-r18" && laneSession != null) {
                        UfldLaneRuntime(laneSession).also { laneInferenceReasonCode = null }
                    } else {
                        laneInferenceReasonCode = when {
                            laneSession == null -> "LANE_SESSION_UNAVAILABLE"
                            laneAsset?.modelType == null -> "LANE_MODEL_TYPE_UNPINNED"
                            else -> "LANE_MODEL_TYPE_UNSUPPORTED"
                        }
                        null
                    }
                    sessions
                }
            }
            if (previous == null) {
                closeModelSessions(opened)
                return@execute
            }
            closeModelSessions(previous)
            runOnUiThread {
                if (!activityDestroyed) {
                    refreshStatus("Model sessions checked")
                }
            }
        }
    }

    private fun loadDeploymentModels(): List<ModelAsset> {
        val source = try {
            assets.open(MODELS_MANIFEST_ASSET).bufferedReader().use { it.readText() }
        } catch (_: Exception) {
            modelManifestReasonCode = "MODEL_MANIFEST_MISSING"
            return fallbackModelAssets()
        }
        return try {
            val decoded = DeploymentModelManifest.decodeStrict(
                source,
                requiredIds = REQUIRED_MODEL_IDS,
                allowedIds = ALLOWED_MODEL_IDS,
            )
            val byId = decoded.associateBy { it.id }
            ALLOWED_MODEL_IDS.map { id -> byId[id] ?: fallbackModelAssets().first { it.id == id } }.also {
                modelManifestReasonCode = null
            }
        } catch (_: Exception) {
            modelManifestReasonCode = "MODEL_MANIFEST_INVALID"
            fallbackModelAssets()
        }
    }

    private fun fallbackModelAssets(): List<ModelAsset> = listOf(
        ModelAsset("detector", "models/object_detector.onnx"),
        ModelAsset("lane", "models/lane_detector.onnx"),
    )

    private fun closeModelSessions(results: Map<String, ModelSessionOpenResult>) {
        results.values.forEach { result ->
            if (result is ModelSessionOpenResult.Ready) {
                result.session.close()
            }
        }
    }

    private fun recordPipelineResult(valid: Boolean) {
        pipelineFreshnessGate.record(SystemClock.elapsedRealtimeNanos(), valid)
    }

    private companion object {
        const val CALIBRATION_FILE = "calibration_profile.json"
        const val MAX_CALIBRATION_CHARS = 1_000_000
        const val MODELS_MANIFEST_ASSET = "models/models_manifest.json"
        const val LANE_INFERENCE_PERIOD_NS = 125_000_000L
        const val TELEMETRY_LOG_INTERVAL = 100L
        const val LANE_TELEMETRY_TAG = "ADAS_LANE_METRICS"
        const val CAMERA_CONTRACT_TAG = "ADAS_CAMERA_CONTRACT"
        val REQUIRED_MODEL_IDS = setOf("lane")
        val ALLOWED_MODEL_IDS = setOf("detector", "lane")
    }
}
