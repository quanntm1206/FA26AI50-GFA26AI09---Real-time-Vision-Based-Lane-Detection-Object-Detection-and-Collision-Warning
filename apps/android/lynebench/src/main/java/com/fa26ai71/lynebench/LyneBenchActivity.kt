package com.fa26ai71.lynebench

import android.app.Activity
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import android.os.BatteryManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import android.widget.TextView
import com.lyne.adas.l1.calibration.CameraGeometry
import com.lyne.adas.l1.camera.ImageBuffers
import com.lyne.adas.l1.config.SettingsStore
import com.lyne.adas.l1.fusion.FusionEngine
import com.lyne.adas.l1.fusion.FusionResult
import com.lyne.adas.l1.fusion.Severity
import com.lyne.adas.l1.inference.BitmapLeadSampler
import com.lyne.adas.l1.inference.CameraFrame
import com.lyne.adas.l1.inference.DetectorProvider
import com.lyne.adas.l1.inference.InferenceScheduler
import com.lyne.adas.l1.inference.ObjectClass
import com.lyne.adas.l1.inference.Perception
import com.lyne.adas.l1.perf.PerfMonitor
import com.lyne.adas.l1.perf.ThermalManager
import com.lyne.adas.l1.perf.TierSelector
import java.io.BufferedWriter
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.atan
import kotlin.math.max

/**
 * addendum 75c harness: Lyne's L1 pipeline (InferenceScheduler -> FusionEngine, unchanged) fed from a video clip instead of CameraX.
 *
 * Extras: video (path under files/, e.g. clips/LaneTeach_<seg>.mp4), speed_csv (video_ms,speed_mps,...), fy, v0, cam_h (A73 calibration of
 * the segment, 1920 x 1080), duration_s (0 = whole clip), run (output folder name). Output: <external files>/LyneBench/<run>/{tracks.csv,
 * frames.csv, perf.csv, meta.txt, DONE}.
 */
class LyneBenchActivity : Activity() {
    private lateinit var out: File
    private lateinit var tracks: BufferedWriter
    private lateinit var frames: BufferedWriter
    private lateinit var perfCsv: BufferedWriter
    private val main = Handler(Looper.getMainLooper())
    private val perf = PerfMonitor()
    private val sampler = BitmapLeadSampler()
    private val frameVideoMs = ConcurrentHashMap<Long, Long>()
    private val frameSubmitMs = ConcurrentHashMap<Long, Long>()
    private val inFlight = AtomicInteger(0)
    private var replay: VideoReplay? = null
    private var scheduler: InferenceScheduler? = null
    private var pool: ImageBuffers? = null
    private var thermal: ThermalManager? = null
    private var fusion: FusionEngine? = null
    private lateinit var geom: CameraGeometry
    private var speedMs = LongArray(0)
    private var speedV = FloatArray(0)
    private var queueDepth = 1
    private var inputPx = 320
    private var frameId = 0L
    @Volatile private var wall0 = -1L
    @Volatile private var video0 = 0L
    @Volatile private var finished = false
    @Volatile private var fusionFrames = 0L
    @Volatile private var warnFrames = 0L
    private lateinit var status: TextView
    private val canvas = Canvas()
    private val matrix = Matrix()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        status = TextView(this).apply { setTextColor(Color.WHITE); textSize = 14f }
        setContentView(status)
        try { start(intent) } catch (t: Throwable) { Log.e(TAG, "start failed", t); fail("start: $t") }
    }

    private fun start(i: Intent) {
        val video = File(filesDir, i.getStringExtra("video") ?: error("video extra"))
        require(video.isFile) { "no video $video" }
        val fy = i.getStringExtra("fy")!!.toFloat()
        val v0 = i.getStringExtra("v0")!!.toFloat()
        val camH = i.getStringExtra("cam_h")!!.toFloat()
        val durS = (i.getStringExtra("duration_s") ?: "0").toInt()
        val run = i.getStringExtra("run") ?: SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        i.getStringExtra("speed_csv")?.let { loadSpeed(File(filesDir, it)) }
        out = File(getExternalFilesDir(null), "LyneBench/$run").apply { mkdirs() }
        // fixed geometry (Lyne videoTestMode style, calibrated A73 values): 1920 x 1080 stream, pitch from the horizon row, roll 0
        val hFov = Math.toDegrees(2.0 * atan(960.0 / fy)).toFloat()
        val vFov = Math.toDegrees(2.0 * atan(540.0 / fy)).toFloat()
        geom = CameraGeometry(hFov, vFov, cameraHeightM = camH, pitchRad = atan((540f - v0) / fy), rollTan = 0f,
            distanceScale = 1f, pitchSigmaRad = 0.015f)

        val config = SettingsStore(this).loadConfig()
        val resolved = TierSelector(this).resolve()
        val profile = resolved.profile
        perf.tierName = resolved.tier.name
        perf.inputResolution = profile.inputResolution
        val dets = DetectorProvider.build(this, config, profile)
        perf.backend = dets.obj.backend
        inputPx = if (profile.useNanoModels) 256 else 320
        queueDepth = profile.inferenceQueueDepth.coerceAtLeast(1)
        fusion = FusionEngine(config, profile.features, 1f, autoCalEnabled = false)
        val pl = ImageBuffers(profile.inputResolution, profile.pixelFormat, capacity = profile.inferenceQueueDepth + 2)
        pool = pl
        scheduler = InferenceScheduler(dets, profile, perf, onResult = ::onPerception,
            recycle = { f -> pl.release(f.bitmap); inFlight.decrementAndGet() })
        scheduler!!.setLaneGeometry(geom.horizonY(0.5f), geom.tanHalfH, geom.tanHalfV, geom.cameraHeightM)
        thermal = ThermalManager(this).also { it.start { st, label -> scheduler?.setThermalStatus(st); perf.thermal = label } }

        tracks = File(out, "tracks.csv").bufferedWriter()
        tracks.write("t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n")
        frames = File(out, "frames.csv").bufferedWriter()
        frames.write("frame_id,video_ms,submit_wall_ms,result_wall_ms,fusion_now_ms\n")
        perfCsv = File(out, "perf.csv").bufferedWriter()
        perfCsv.write("wall_ms,fps,total_ms,object_ms,lines_ms,lane_ms,sign_ms,dropped,processed,backend,tier,input,thermal,degrade,battery,batt_temp_c\n")
        File(out, "meta.txt").writeText(
            "lyne_commit=09da6dc\nvideo=${video.name}\ntier=${resolved.tier} overridden=${resolved.overridden} probe=${resolved.probe}\n" +
                "obj=${dets.obj.name} backend=${dets.obj.backend} stub=${dets.obj.isStub} lane=${dets.lane.name} sign=${dets.sign.name} " +
                "lines=${dets.lines != null}\nprofile=$profile\nconfig=$config\ngeom hFov=$hFov vFov=$vFov camH=$camH pitch=${geom.pitchRad}\n" +
                "battery_start=${battery()}\nspeed_rows=${speedMs.size}\n")
        Log.i(TAG, "start ${video.name} tier=${resolved.tier} obj=${dets.obj.name}/${dets.obj.backend} input=${profile.inputResolution}")

        replay = VideoReplay(this, Uri.fromFile(video), realtime = true, onEos = { main.post { finish("eos") } },
            wantFrame = null) { bmp, _, videoMs -> onVideoFrame(bmp, videoMs) }     // convert every frame, as CameraX RGBA analysis does
        replay!!.start()
        main.postDelayed(perfTick, 1000L)
        if (durS > 0) main.postDelayed({ finish("duration") }, durS * 1000L)
    }

    /** decoder thread: FrameAnalyzer semantics (pooled square bitmap, drop when the pool or the scheduler is busy). */
    private fun onVideoFrame(src: Bitmap, videoMs: Long) {
        if (finished) return
        val id = frameId++
        val dst = pool?.acquire()
        if (dst == null) { perf.frameDropped(); return }
        val s = dst.width.toFloat()
        matrix.reset()
        matrix.postScale(s / src.width, s / src.height)          // FrameConverter: independent x / y squash, rotation 0
        canvas.setBitmap(dst)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(src, matrix, paint)
        canvas.setBitmap(null)
        val now = System.currentTimeMillis()
        if (wall0 < 0) { wall0 = now; video0 = videoMs }
        frameVideoMs[id] = videoMs
        frameSubmitMs[id] = now
        inFlight.incrementAndGet()
        if (scheduler?.submit(CameraFrame(dst, timestampNs = videoMs * 1_000_000L, rotationDegrees = 0, frameId = id)) != true) {
            inFlight.decrementAndGet()
            pool?.release(dst)
            frameVideoMs.remove(id); frameSubmitMs.remove(id)
        }
    }

    /** inference thread (AdasController.onPerception without the UI / sensors / alerts). */
    private fun onPerception(p: Perception) {
        val f = fusion ?: return
        val wall = System.currentTimeMillis()
        val vms = frameVideoMs.remove(p.frameId) ?: return
        val sub = frameSubmitMs.remove(p.frameId) ?: wall
        val nowMs = video0 + (wall - wall0)
        sampler.bitmap = p.frame?.bitmap
        val r = try {
            f.update(p = p, speedMps = speedAt(vms), yawRate = 0f, geom = geom,
                inputPx = if (p.objectInputPx > 0) p.objectInputPx else inputPx, nowMs = nowMs, pixels = sampler)
        } finally { sampler.bitmap = null }
        if (finished) return
        synchronized(this) {
            writeRow(r, vms)
            frames.write("${p.frameId},$vms,$sub,$wall,$nowMs\n")
        }
        fusionFrames++
    }

    private fun lv(s: Severity): Int = when (s) { Severity.CAUTION -> 1; Severity.CRITICAL -> 2; else -> 0 }

    private fun writeRow(r: FusionResult, vms: Long) {
        val lf = lv(r.fcw); val lvru = lv(r.vru)
        val level = max(lf, lvru)
        if (level > 0) warnFrames++
        val vruObj = r.objects.filter { it.cls.isVru && it.inPath }.minByOrNull { it.distanceM ?: Float.MAX_VALUE }
        val leadObj = r.objects.firstOrNull { it.id == r.leadId }
        val useVru = lvru > lf && vruObj != null
        val box = if (useVru) vruObj!!.box else (r.leadBox ?: vruObj?.box)
        val obj = if (useVru) vruObj else (leadObj ?: if (r.leadBox == null) vruObj else null)
        val dist = if (useVru) vruObj!!.distanceM else r.leadDistanceM
        val sb = StringBuilder(160)
        sb.append(vms * 1_000_000L).append(',').append(fusionFrames + 1).append(',').append(vms).append(',')
        sb.append(obj?.id ?: "").append(',').append(obj?.let { app(it.cls) } ?: "").append(',').append(r.leadDistanceConf?.let { f4(it) } ?: "").append(',')
        if (box != null) sb.append(f2(box.left * 1920f)).append(',').append(f2(box.top * 1080f)).append(',').append(f2(box.right * 1920f)).append(',')
            .append(f2(box.bottom * 1080f)).append(',') else sb.append(",,,,")
        val d = dist?.takeIf { !it.isNaN() }
        sb.append(d?.let { f3(it) } ?: "").append(',').append(d?.let { f3(it) } ?: "").append(',')
        sb.append(r.ttcSec?.takeIf { !it.isNaN() }?.let { f4(it) } ?: "").append(',').append(level).append(",1,,0\n")
        tracks.write(sb.toString())
    }

    private fun app(c: ObjectClass): String = when (c) {
        ObjectClass.CAR, ObjectClass.AUTORICKSHAW -> "car"; ObjectClass.TRUCK -> "truck"; ObjectClass.BUS -> "bus"
        ObjectClass.MOTORCYCLE -> "motorcycle"; ObjectClass.BICYCLE -> "bicycle"; ObjectClass.PEDESTRIAN -> "pedestrian"; else -> c.name.lowercase()
    }

    private fun f2(v: Float) = String.format(Locale.US, "%.2f", v)
    private fun f3(v: Float) = String.format(Locale.US, "%.3f", v)
    private fun f4(v: Float) = String.format(Locale.US, "%.4f", v)

    private fun loadSpeed(f: File) {
        val rows = f.readLines().drop(1).mapNotNull { l ->
            val c = l.split(','); if (c.size < 2) null else c[0].toDoubleOrNull()?.let { t -> c[1].toFloatOrNull()?.let { v -> t.toLong() to v } }
        }.sortedBy { it.first }
        speedMs = LongArray(rows.size) { rows[it].first }
        speedV = FloatArray(rows.size) { rows[it].second }
    }

    /** nearest ego-csv speed within 0.3 s (run_tiera.speed_lookup), else NaN. */
    private fun speedAt(vms: Long): Float {
        if (speedMs.isEmpty()) return Float.NaN
        var j = java.util.Arrays.binarySearch(speedMs, vms)
        if (j < 0) j = -j - 1
        var best = -1; var bd = Long.MAX_VALUE
        for (k in intArrayOf(j - 1, j)) if (k in speedMs.indices) { val dd = kotlin.math.abs(speedMs[k] - vms); if (dd < bd) { bd = dd; best = k } }
        return if (best >= 0 && bd <= 300) speedV[best] else Float.NaN
    }

    private fun battery(): String {
        val b = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return ","
        val plugged = b.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)
        return "${b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)},${b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0},plugged=$plugged"
    }

    private val perfTick = object : Runnable {
        override fun run() {
            if (finished) return
            val s = perf.snapshot()
            val st = s.stageMs
            val bt = battery().split(',')
            synchronized(this@LyneBenchActivity) {
                perfCsv.write("${System.currentTimeMillis()},${f2(s.fps)},${f2(s.totalMs)},${f2(st["object"] ?: Float.NaN)},${f2(st["lines"] ?: Float.NaN)}," +
                    "${f2(st["lane"] ?: Float.NaN)},${f2(st["sign"] ?: Float.NaN)},${s.droppedFrames},${s.processedFrames},${s.backend},${s.tierName}," +
                    "${s.inputResolution},${s.thermal},${s.degradeLevel},${bt[0]},${bt.getOrElse(1) { "" }}\n")
            }
            status.text = "Lyne bench ${out.name}\nfps ${f2(s.fps)}  total ${f2(s.totalMs)} ms  obj ${f2(st["object"] ?: Float.NaN)} ms\n" +
                "fusion frames $fusionFrames  warn frames $warnFrames  dropped ${s.droppedFrames}\ntier ${s.tierName} ${s.backend} thermal ${s.thermal}"
            main.postDelayed(this, 1000L)
        }
    }

    private fun finish(why: String) {
        if (finished) return
        finished = true
        replay?.stop()
        thermal?.stop()
        Thread {
            scheduler?.close()
            synchronized(this) {
                runCatching { tracks.close(); frames.close(); perfCsv.close() }
                File(out, "meta.txt").appendText("end=$why\nbattery_end=${battery()}\nfusion_frames=$fusionFrames\nwarn_frames=$warnFrames\n" +
                    "dropped=${perf.snapshot().droppedFrames}\n")
                File(out, "DONE").writeText(why)
            }
            Log.i(TAG, "done $why fusion=$fusionFrames")
            pool?.recycleAll()
            main.post { finishAndRemoveTask() }
        }.start()
    }

    private fun fail(msg: String) {
        runCatching { File(getExternalFilesDir(null), "LyneBench/FAILED.txt").writeText(msg) }
        finishAndRemoveTask()
    }

    override fun onDestroy() {
        if (!finished && ::out.isInitialized) finish("destroy")
        super.onDestroy()
    }

    companion object { private const val TAG = "LyneBench" }
}
