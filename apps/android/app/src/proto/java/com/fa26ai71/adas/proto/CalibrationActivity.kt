package com.fa26ai71.adas.proto

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.Button
import android.widget.ProgressBar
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
import com.fa26ai71.adas.R
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Setup screen of the virtual lane (app_fps_protocol_v1 amendment 6, candidate CAL), opened from the "Setup lane ảo" button of the proto
 * main screen: camera preview with the live lanes and the vanishing-point marker, the step text, progress, Start / Retry / Save / Reset.
 * The steps and their validation are [VirtualLaneCalibration]; Save writes the result to [VirtualLaneCalStore] (SharedPreferences
 * "virtual_lane_cal"), Reset removes it.
 *
 * ProtoActivity keeps its model loading private (loadModels, tied to its headless / settings state), so there is no shared helper to reuse:
 * this screen opens the lane model alone ([AppDefaults.LANE_MODEL], else the GPU student) through [LaneVariants.open] and runs it in a
 * lane-only [AdasPipeline] (no detector, no marking, no lane events, sync lane mode, lane_smooth v1: the cleaned lanes the HUD draws).
 * Each frame runs on the camera analysis thread; the frame the calibration reads is the one whose lanes are drawn.
 */
class CalibrationActivity : ComponentActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: ProtoOverlayView
    private lateinit var stepText: TextView
    private lateinit var statusText: TextView
    private lateinit var storedText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var startBtn: Button
    private lateinit var retryBtn: Button
    private lateinit var saveBtn: Button
    private lateinit var resetBtn: Button

    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val loadExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    @Volatile private var pipeline: AdasPipeline? = null
    @Volatile private var laneRuntime: com.fa26ai71.adas.marking.LaneRuntime? = null
    @Volatile private var modelFailed = false
    /** Created with the size of the first camera frame (a frame of another size starts over); read by the buttons on the UI thread. */
    @Volatile private var calibration: VirtualLaneCalibration? = null
    @Volatile private var destroyed = false

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else Toast.makeText(this, R.string.cal_no_camera, Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_calibration)
        title = getString(R.string.cal_title)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        preview = findViewById(R.id.cal_preview)
        overlay = findViewById(R.id.cal_overlay)
        stepText = findViewById(R.id.cal_step_text)
        statusText = findViewById(R.id.cal_status_text)
        storedText = findViewById(R.id.cal_stored_text)
        progressBar = findViewById(R.id.cal_progress)
        startBtn = findViewById(R.id.cal_btn_start)
        retryBtn = findViewById(R.id.cal_btn_retry)
        saveBtn = findViewById(R.id.cal_btn_save)
        resetBtn = findViewById(R.id.cal_btn_reset)

        startBtn.setOnClickListener { calibration?.start() }
        retryBtn.setOnClickListener { calibration?.retry() }
        saveBtn.setOnClickListener { save() }
        resetBtn.setOnClickListener { reset() }
        startBtn.isEnabled = false
        stepText.setText(R.string.cal_step_straight)
        statusText.setText(R.string.cal_loading)
        showStored()
        overlay.state = OverlayState(hudVisible = false, srcW = 1280, srcH = 720)

        loadPipeline()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun loadPipeline() {
        loadExecutor.execute {
            try {
                val sizePrior = RangeSizePrior.fromJson(assets.open("size_prior_v1.json").bufferedReader().use { it.readText() })
                val safeGap = SafeGapRule.fromJson(assets.open("safe_gap_rule_v2.json").bufferedReader().use { it.readText() })
                var rt = LaneVariants.open(
                    assets, filesDir, AppDefaults.LANE_MODEL, LANE_THREADS_DEFAULT, true,
                    onFail = { Log.w(TAG, "lane ${AppDefaults.LANE_MODEL} unavailable: $it") }, nativeLibDir = applicationInfo.nativeLibraryDir,
                )
                if (rt == null) {
                    rt = LaneVariants.open(
                        assets, filesDir, FALLBACK_LANE_MODEL, LANE_THREADS_DEFAULT, true,
                        onFail = { Log.w(TAG, "lane $FALLBACK_LANE_MODEL unavailable: $it") }, nativeLibDir = applicationInfo.nativeLibraryDir,
                    )
                }
                if (rt == null) {
                    modelFailed = true
                    runOnUiThread { statusText.setText(R.string.cal_no_model) }
                    return@execute
                }
                laneRuntime = rt
                val crop = getSharedPreferences("adas_proto", MODE_PRIVATE).getFloat("lane_crop_top", 0.17f).toDouble()
                pipeline = AdasPipeline(
                    null, null, rt, sizePrior, safeGap, 1.6, null, 0.45f, false,
                    cropTopFraction = crop, preferClrnet = true, laneEventsOn = false,
                )
                Log.i(TAG, "lane-only pipeline ready")
            } catch (t: Throwable) {
                modelFailed = true
                Log.e(TAG, "loadPipeline", t)
                runOnUiThread { statusText.text = getString(R.string.cal_no_model) + ": " + t.message }
            }
        }
    }

    private fun selector(): ResolutionSelector = ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
        .setResolutionStrategy(
            ResolutionStrategy(android.util.Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER),
        ).build()

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val previewUse = Preview.Builder().setResolutionSelector(selector()).build().also { it.surfaceProvider = preview.surfaceProvider }
            val analysis = ImageAnalysis.Builder().setResolutionSelector(selector())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build().also {
                    it.setAnalyzer(analysisExecutor) { image ->
                        try {
                            onCameraFrame(image)
                        } catch (t: Throwable) {
                            Log.e(TAG, "analyzer", t)
                        } finally {
                            image.close()
                        }
                    }
                }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUse, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun upright(image: ImageProxy): Bitmap {
        val raw = image.toBitmap()
        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return raw
        val out = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rot.toFloat()) }, true)
        raw.recycle()
        return out
    }

    private fun onCameraFrame(image: ImageProxy) {
        val pipe = pipeline ?: return
        val bmp = upright(image)
        val w = bmp.width
        val h = bmp.height
        val cal = calibration?.takeIf { it.imageW == w && it.imageH == h }
            ?: VirtualLaneCalibration(w, h).also { calibration = it }
        val tNs = SystemClock.elapsedRealtimeNanos()
        val out = pipe.process(bmp, tNs, runLane = true)
        val prog = cal.onFrame(tNs / 1_000_000L, out.lanes)
        val vp = prog.vp?.let { it.x to it.y } ?: if (out.vpX != null && out.vpY != null) out.vpX to out.vpY else null
        // finished: show the corridor that was learned (alpha 1 hides the live lanes, so the two cannot be mistaken for each other)
        val result = prog.result
        val state = OverlayState(
            lanes = out.lanes,
            hudVisible = false,
            srcW = w,
            srcH = h,
            fitCenter = false,
            vpMarker = vp,
            virtualLane = result?.let { runCatching { it.virtualLane(w, h) }.getOrNull() },
            virtualAlpha = if (result != null) 1f else 0f,
        )
        runOnUiThread {
            if (destroyed) return@runOnUiThread
            overlay.state = state
            render(prog)
        }
    }

    private fun render(p: VirtualLaneCalibration.Progress) {
        stepText.setText(
            when (p.step) {
                VirtualLaneCalibration.Step.STRAIGHT -> R.string.cal_step_straight
                VirtualLaneCalibration.Step.LEFT_ON_MARKING -> R.string.cal_step_left
                VirtualLaneCalibration.Step.RIGHT_ON_MARKING -> R.string.cal_step_right
                VirtualLaneCalibration.Step.DONE -> R.string.cal_step_done
            },
        )
        val pct = (p.fraction * 100f).roundToInt()
        progressBar.progress = if (p.step == VirtualLaneCalibration.Step.DONE) 100 else pct
        statusText.text = when {
            p.failure != null -> getString(failureText(p.failure))
            p.step == VirtualLaneCalibration.Step.DONE -> ""
            p.running -> getString(R.string.cal_progress, pct, p.samples)
            else -> getString(R.string.cal_press_start)
        }
        startBtn.isEnabled = !p.running && p.failure == null && p.step != VirtualLaneCalibration.Step.DONE
        saveBtn.isEnabled = p.result != null
    }

    private fun failureText(f: VirtualLaneCalibration.Failure): Int = when (f) {
        VirtualLaneCalibration.Failure.VP_FEW -> R.string.cal_fail_vp_few
        VirtualLaneCalibration.Failure.VP_UNSTABLE -> R.string.cal_fail_vp_unstable
        VirtualLaneCalibration.Failure.NO_LEFT_LANE -> R.string.cal_fail_no_left
        VirtualLaneCalibration.Failure.NO_RIGHT_LANE -> R.string.cal_fail_no_right
        VirtualLaneCalibration.Failure.ORDER -> R.string.cal_fail_order
        VirtualLaneCalibration.Failure.WIDTH -> R.string.cal_fail_width
    }

    private fun save() {
        val r = calibration?.result
        if (r == null) {
            Toast.makeText(this, R.string.cal_nothing_to_save, Toast.LENGTH_SHORT).show()
            return
        }
        VirtualLaneCalStore.save(this, r)
        Toast.makeText(this, R.string.cal_saved, Toast.LENGTH_SHORT).show()
        showStored()
    }

    private fun reset() {
        VirtualLaneCalStore.clear(this)
        calibration?.restart()
        Toast.makeText(this, R.string.cal_reset_done, Toast.LENGTH_SHORT).show()
        showStored()
    }

    private fun showStored() {
        val c = VirtualLaneCalStore.load(this)
        storedText.text = if (c == null) {
            getString(R.string.cal_none_stored)
        } else {
            getString(R.string.cal_stored, c.xLeft.roundToInt(), c.xRight.roundToInt(), c.vpX.roundToInt(), c.vpY.roundToInt())
        }
    }

    override fun onDestroy() {
        destroyed = true
        analysisExecutor.shutdownNow()
        runCatching { analysisExecutor.awaitTermination(500, java.util.concurrent.TimeUnit.MILLISECONDS) }
        val lane = laneRuntime
        laneRuntime = null
        pipeline = null
        (lane as? AutoCloseable)?.let { runCatching { it.close() } }
        loadExecutor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "AdasCalibration"
        /** Used when the HTP student cannot be opened (a build without the QNN runtime). */
        private const val FALLBACK_LANE_MODEL = "ufldv2s800_gpu"
    }
}
