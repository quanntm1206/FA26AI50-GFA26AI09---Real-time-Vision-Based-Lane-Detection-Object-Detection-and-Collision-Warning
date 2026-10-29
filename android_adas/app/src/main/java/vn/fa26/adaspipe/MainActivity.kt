package vn.fa26.adaspipe

import android.app.Activity
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.TextView
import com.fa26ai71.adas.inference.OrtFileSession
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.marking.MarkingRuntime
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Started by `scripts/07_phone_run.py` through `adb shell am start -n vn.fa26.adaspipe/.MainActivity --es mode ...`.
 * Extras: mode (pipeline | stream), video (absolute path on the phone), gps (file name in the app files dir, optional),
 * start_ms, max_ms, ep (cpu | xnnpack), threads, parallel (bool), out (run folder name), port, jpeg_q, show (bool).
 * Inputs (models, pipe_config.json, gps) live in getExternalFilesDir(null); results go to <files>/runs/<out>/:
 * frames.jsonl (pipeline) or stream.jsonl (stream), run.json, DONE.
 */
class MainActivity : Activity() {
    private lateinit var view: ImageView
    private lateinit var status: TextView
    private var liveSurface: android.view.SurfaceView? = null
    private var overlay: OverlayView? = null
    private val surfaceReady = java.util.concurrent.CountDownLatch(1)

    override fun onCreate(b: Bundle?) {
        super.onCreate(b)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        view = ImageView(this).apply { scaleType = ImageView.ScaleType.FIT_CENTER; setBackgroundColor(Color.BLACK) }
        status = TextView(this).apply { setTextColor(Color.WHITE); textSize = 12f; setBackgroundColor(0x88000000.toInt()) }
        val x = intent
        if (x.getStringExtra("mode") == "prepare") {
            // dirs must be created by the app itself: on some One UI builds (Tab S9 FE) the app cannot read or write
            // folders that adb created under its external files dir (EACCES)
            val files = getExternalFilesDir(null)!!
            File(files, "models").mkdirs(); File(files, "runs").mkdirs()
            File(files, "READY").writeText("ok")
            finish(); return
        }
        if (x.getStringExtra("mode") == "live") {
            // 16:9 video area centred on the landscape screen, overlay on top
            val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
            val sv = android.view.SurfaceView(this); val ov = OverlayView(this, 1280, 720)
            liveSurface = sv; overlay = ov
            root.addView(sv); root.addView(ov); root.addView(status)
            setContentView(root)
            root.post {
                val h = root.height; val w = minOf(root.width, h * 16 / 9)
                for (v in listOf(sv, ov)) v.layoutParams = FrameLayout.LayoutParams(w, w * 9 / 16, android.view.Gravity.CENTER)
            }
            sv.holder.addCallback(object : android.view.SurfaceHolder.Callback {
                override fun surfaceCreated(holder: android.view.SurfaceHolder) = surfaceReady.countDown()
                override fun surfaceChanged(holder: android.view.SurfaceHolder, f: Int, w: Int, h: Int) {}
                override fun surfaceDestroyed(holder: android.view.SurfaceHolder) {}
            })
        } else setContentView(FrameLayout(this).apply { addView(view); addView(status) })
        Thread({ run(x) }, "adaspipe").start()
    }

    private fun ui(s: String) = runOnUiThread { status.text = s }

    private fun run(x: Intent) {
        val files = getExternalFilesDir(null)!!
        val outDir = File(files, "runs/" + (x.getStringExtra("out") ?: "run")).apply { mkdirs() }
        File(outDir, "DONE").delete()
        val meta = JSONObject()
        try {
            val cfg = PipeConfig.load(File(files, "pipe_config.json"))
            val mode = x.getStringExtra("mode") ?: "pipeline"
            val video = x.getStringExtra("video")!!
            val startMs = x.getLongExtra("start_ms", 0L)
            val maxMs = x.getLongExtra("max_ms", -1L).takeIf { it > 0 }
            val gps = x.getStringExtra("gps")?.let { Gps(File(files, it)) }
            meta.put("mode", mode).put("video", video).put("start_ms", startMs).put("max_ms", maxMs ?: JSONObject.NULL)
                .put("device", Build.MODEL).put("sdk", Build.VERSION.SDK_INT).put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "")
            val src = VideoFrames(video, cfg.frameW, cfg.frameH, cfg.fpsOut, startMs, maxMs)
            meta.put("src_format", src.format.toString())
            when (mode) {
                "stream" -> stream(x, cfg, src, gps, outDir, meta)
                "live" -> live(x, cfg, src, gps, outDir, meta, files, video, startMs, maxMs)
                else -> pipeline(x, cfg, src, gps, outDir, meta, files)
            }
            src.close()
        } catch (e: Throwable) {
            meta.put("error", e.toString()).put("trace", e.stackTraceToString().take(4000))
            ui("ERROR $e")
        }
        File(outDir, "run.json").writeText(meta.toString(1))
        File(outDir, "DONE").writeText("ok")
    }

    private fun buildPipe(x: Intent, cfg: PipeConfig, files: File, meta: JSONObject, live: Boolean): Pipeline {
        val ep = x.getStringExtra("ep") ?: "cpu"
        val epLane = x.getStringExtra("ep_lane") ?: ep
        val threads = x.getIntExtra("threads", 0)
        val threadsDet = x.getIntExtra("threads_det", threads)    // E4: separate pools so the two branches do not
        val threadsLane = x.getIntExtra("threads_lane", threads)  // each grab every core (0 = ORT default)
        val parallel = x.getBooleanExtra("parallel", true)
        val detModel = x.getStringExtra("det_model") ?: "d1_rfs_960.onnx"
        val laneModel = x.getStringExtra("lane_model") ?: "clrnet-r18.onnx"
        val laneEvery = x.getIntExtra("lane_every", 1)
        val m = File(files, "models")
        val detBackend = x.getStringExtra("det_backend") ?: "onnx"   // onnx | litert (GPU delegate) | litert_cpu
        val det = if (detBackend.startsWith("litert")) {
            val be = LiteRtDetBackend(File(m, detModel).path, detBackend == "litert", threadsDet, 4 + cfg.names.size)
            meta.put("litert", be.shapes)
            YoloD1(be, cfg)
        } else YoloD1(OrtFileSession("d1", File(m, detModel).path, ep, threadsDet), cfg)
        meta.put("det_backend", detBackend)
        // lane_model "bn.tflite+head.onnx": E4 split, backbone on the LiteRT GPU delegate (ep_lane litert_cpu = CPU)
        val clr = if ("+" in laneModel) {
            val (bn, hd) = laneModel.split("+")
            val sp = LiteRtLaneSplit(File(m, bn).path, File(m, hd).path, epLane != "litert_cpu", threadsLane)
            meta.put("lane_litert", sp.shapes)
            ClrnetLaneRuntime(null, sp::infer)
        } else ClrnetLaneRuntime(OrtFileSession("clrnet", File(m, laneModel).path, epLane, threadsLane))
        val mk = MarkingRuntime(OrtFileSession("c16", File(m, "marking_c16_ensemble.onnx").path, "cpu", 1))
        meta.put("ep", ep).put("ep_lane", epLane).put("threads", threads).put("threads_det", threadsDet)
            .put("threads_lane", threadsLane).put("parallel", parallel).put("det_model", detModel).put("lane_model", laneModel)
            .put("lane_every", laneEvery).put("imgsz", cfg.imgsz).put("det_input_hw", JSONArray(det.inputHW.toList()))
            .put("thermal_start", thermal())
        return Pipeline(cfg, det, ByteTrack(cfg.tracker), clr, mk, parallel, laneEvery, useVideoTime = live)
    }

    /**
     * Live (real-time simulation): the video plays to the screen at 30 fps like a camera; the inference thread always
     * takes the frame on screen now, so frames are dropped whenever processing is slower than the video. Logs per
     * processed frame the latency from "frame shown" to "result ready", and the processed rate.
     */
    private fun live(x: Intent, cfg: PipeConfig, src: VideoFrames, gps: Gps?, outDir: File, meta: JSONObject, files: File,
                     video: String, startMs: Long, maxMs: Long?) {
        val pipe = buildPipe(x, cfg, files, meta, live = true)
        surfaceReady.await()
        val player = SurfacePlayer(video, liveSurface!!.holder.surface, startMs, maxMs)
        player.start()
        val interp = x.getBooleanExtra("display_interp", false)   // E4b-B: boxes extrapolated to the frame on screen
        if (interp) overlay?.clock = { player.videoMsNow() }
        meta.put("display_interp", interp)
        val wall0 = System.nanoTime()
        var n = 0
        File(outDir, "frames.jsonl").bufferedWriter().use { w ->
            while (player.running) {
                val want = player.videoMsNow()
                val tw = System.nanoTime()
                val vms = src.frameAt(want) ?: break
                val msGrab = (System.nanoTime() - tw) / 1e6
                val r = pipe.process(src.argb, src.bitmap, vms, gps?.at(vms.toDouble()))
                val lat = (System.nanoTime() - player.wallNsFor(vms)) / 1e6
                val j = toJson(r).put("ms_grab", msGrab).put("ms_convert", src.lastConvertMs).put("latency_ms", lat)
                if (n % 20 == 0) j.put("thermal", thermal())
                w.write(j.toString()); w.newLine()
                n++
                val fps = n / ((System.nanoTime() - wall0) / 1e9)
                overlay?.status = String.format(Locale.US, "%.1f fps proc | latency %.0f ms%s", fps, lat, if (interp) " | interp" else "")
                overlay?.result = r
                runOnUiThread { overlay?.invalidate() }
            }
        }
        pipe.close()
        meta.put("n_frames", n).put("wall_s", (System.nanoTime() - wall0) / 1e9).put("frames_shown", player.shown)
            .put("thermal_end", thermal())
    }

    private fun thermal(): JSONObject {
        val pm = getSystemService(PowerManager::class.java)
        val bat = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return JSONObject().put("thermal_status", pm.currentThermalStatus)
            .put("battery_temp_c", (bat?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1) / 10.0)
    }

    private fun pipeline(x: Intent, cfg: PipeConfig, src: VideoFrames, gps: Gps?, outDir: File, meta: JSONObject, files: File) {
        val ep = x.getStringExtra("ep") ?: "cpu"
        val threads = x.getIntExtra("threads", 0)
        val parallel = x.getBooleanExtra("parallel", true)
        val show = x.getBooleanExtra("show", true)
        val m = File(files, "models")
        val pipe = buildPipe(x, cfg, files, meta, live = false)
        val wall0 = System.nanoTime()
        var n = 0
        val canvasBmp = Bitmap.createBitmap(cfg.frameW, cfg.frameH, Bitmap.Config.ARGB_8888)
        File(outDir, "frames.jsonl").bufferedWriter().use { w ->
            while (true) {
                val tw = System.nanoTime()
                val vms = src.next() ?: break
                val msDecode = (System.nanoTime() - tw) / 1e6
                val r = pipe.process(src.argb, src.bitmap, vms, gps?.at(vms.toDouble()))
                val j = toJson(r).put("ms_decode", msDecode).put("ms_convert", src.lastConvertMs)
                if (n % 50 == 0) j.put("thermal", thermal())
                w.write(j.toString()); w.write("\n")
                n++
                if (show) { drawOverlay(canvasBmp, src.bitmap, r); runOnUiThread { view.setImageBitmap(canvasBmp) } }
                if (n % 10 == 0) ui(String.format(Locale.US, "M1 on-device  frame %d  t=%.1fs  e2e %.0f ms  decode %.0f ms  FCW %d",
                    n, vms / 1000.0, r.ms["e2e"], msDecode, r.fcwLevel))
            }
        }
        pipe.close()
        meta.put("n_frames", n).put("wall_s", (System.nanoTime() - wall0) / 1e9).put("thermal_end", thermal())
        ui("M1 done: $n frames")
    }

    private fun stream(x: Intent, cfg: PipeConfig, src: VideoFrames, gps: Gps?, outDir: File, meta: JSONObject) {
        val st = Streamer(x.getIntExtra("port", 5577), x.getIntExtra("jpeg_q", 85), x.getBooleanExtra("queue", false))
        val period = 1e9 / cfg.fpsOut
        val wall0 = System.nanoTime()
        var n = 0; var sent = 0
        val log = File(outDir, "stream.jsonl").bufferedWriter()
        while (true) {
            val tw = System.nanoTime()
            val vms = src.next() ?: break
            val msDecode = (System.nanoTime() - tw) / 1e6
            val due = wall0 + (n * period).toLong()   // live-camera pacing: frame n is available at n / fps
            val wait = due - System.nanoTime()
            if (wait > 0) Thread.sleep(wait / 1_000_000, (wait % 1_000_000).toInt())
            val ok = st.send(n, vms, gps?.at(vms.toDouble()), src.bitmap, msDecode)
            if (ok) sent++
            log.write(JSONObject().put("frame", n).put("video_ms", vms).put("sent", ok).put("decode_ms", msDecode)
                .put("late_ms", -wait / 1e6).toString()); log.write("\n")
            n++
            if (n % 10 == 0) ui("M2 stream  frame $n  sent $sent  dropped ${st.dropped}")
        }
        st.waitIdle(5000)
        log.close()
        File(outDir, "acks.jsonl").writeText(synchronized(st.acks) { st.acks.joinToString("\n") { it.toString() } })
        st.close()
        meta.put("n_frames", n).put("sent", sent).put("dropped", st.dropped).put("wall_s", (System.nanoTime() - wall0) / 1e9)
            .put("thermal_end", thermal())
        ui("M2 done: $n frames, sent $sent, dropped ${st.dropped}")
    }

    private fun toJson(r: FrameResult): JSONObject {
        val objs = JSONArray()
        for (o in r.objects) objs.put(JSONObject().put("track_id", o.trackId).put("cls", o.cls).put("conf", o.conf)
            .put("box", JSONArray(o.box.map { Math.round(it * 10) / 10.0 })).put("z_m", o.zM).put("ttc_s", o.ttcS ?: JSONObject.NULL)
            .put("level", o.level).put("in_path", o.inPath).put("lateral_m", o.lateralM))
        val lanes = JSONArray(r.lanes.map { l -> JSONArray(l.map { JSONArray(listOf(Math.round(it.x * 10) / 10.0, Math.round(it.y * 10) / 10.0)) }) })
        return JSONObject().put("frame", r.frame).put("t_ns", r.videoMs * 1_000_000).put("objects", objs)
            .put("lane", JSONObject().put("lanes", lanes).put("ego_idx", JSONArray(listOf(r.egoIdx.first, r.egoIdx.second)))
                .put("marking", JSONObject().put("left", r.marking.first ?: JSONObject.NULL).put("right", r.marking.second ?: JSONObject.NULL)))
            .put("corridor_rule", "fixed").put("fcw_level", r.fcwLevel).put("ego_speed_mps", r.egoSpeed ?: JSONObject.NULL)
            .put("thw_s", r.thwS ?: JSONObject.NULL).put("fcw_muted_low_speed", r.muted).put("ms", JSONObject(r.ms))
    }

    /** adas.overlay.anonymize: pixelate lower half of vehicle boxes (plates), top quarter of person boxes (faces). */
    private fun pixelate(c: Canvas, frame: Bitmap, r: FrameResult, k: Int = 12) {
        val p = Paint().apply { isFilterBitmap = false }
        for (o in r.objects) {
            var x1 = o.box[0].toInt(); var y1 = o.box[1].toInt(); var x2 = o.box[2].toInt(); var y2 = o.box[3].toInt()
            when (o.cls) {
                "car", "truck", "bus", "motorcycle", "bicycle" -> y1 = (y1 + y2) / 2
                "pedestrian", "rider" -> y2 = y1 + maxOf(4, (y2 - y1) / 4)
                else -> continue
            }
            x1 = x1.coerceIn(0, frame.width); x2 = x2.coerceIn(0, frame.width); y1 = y1.coerceIn(0, frame.height); y2 = y2.coerceIn(0, frame.height)
            if (x2 - x1 < 2 || y2 - y1 < 2) continue
            val roi = Bitmap.createBitmap(frame, x1, y1, x2 - x1, y2 - y1)
            val small = Bitmap.createScaledBitmap(roi, maxOf(1, (x2 - x1) / k), maxOf(1, (y2 - y1) / k), true)
            c.drawBitmap(small, null, android.graphics.Rect(x1, y1, x2, y2), p)
            roi.recycle(); small.recycle()
        }
    }

    /** Same colours as adas/overlay.py (BGR there, ARGB here). */
    private fun drawOverlay(dst: Bitmap, frame: Bitmap, r: FrameResult) {
        val c = Canvas(dst)
        c.drawBitmap(frame, 0f, 0f, null)
        pixelate(c, frame, r)
        val p = Paint().apply { style = Paint.Style.STROKE; isAntiAlias = true }
        r.lanes.forEachIndexed { i, l ->
            val ego = i == r.egoIdx.first || i == r.egoIdx.second
            p.color = if (ego) Color.rgb(0, 255, 255) else Color.rgb(180, 180, 180); p.strokeWidth = if (ego) 3f else 1f
            for (k in 1 until l.size) c.drawLine(l[k - 1].x.toFloat(), l[k - 1].y.toFloat(), l[k].x.toFloat(), l[k].y.toFloat(), p)
        }
        val lvl = intArrayOf(Color.rgb(80, 200, 80), Color.rgb(255, 200, 0), Color.rgb(255, 0, 0))
        val t = Paint().apply { textSize = 14f; isAntiAlias = true }
        for (o in r.objects) {
            p.color = if (o.inPath) lvl[o.level] else Color.rgb(160, 160, 160); p.strokeWidth = 2f
            c.drawRect(o.box[0].toFloat(), o.box[1].toFloat(), o.box[2].toFloat(), o.box[3].toFloat(), p)
            t.color = p.color
            c.drawText("${o.cls} ${"%.0f".format(o.zM)}m ${o.ttcS?.let { "%.1fs".format(it) } ?: "-"}", o.box[0].toFloat(), maxOf(12f, o.box[1].toFloat() - 4), t)
        }
        val bg = Paint().apply { color = Color.BLACK }
        c.drawRect(0f, 0f, dst.width.toFloat(), 24f, bg)
        var banner = "ON-DEVICE A73 | FCW ${arrayOf("Safe", "Warning", "Critical")[r.fcwLevel]} | L=${r.marking.first} R=${r.marking.second}"
        r.egoSpeed?.let { banner += String.format(Locale.US, " | v=%.0fkm/h", it * 3.6) }
        r.thwS?.let { banner += String.format(Locale.US, " THW=%.1fs", it) }
        if (r.muted) banner += " (FCW muted: low speed)"
        banner += String.format(Locale.US, " | %.0f ms", r.ms["e2e"])
        t.color = lvl[r.fcwLevel]; t.textSize = 15f
        c.drawText(banner, 6f, 17f, t)
    }
}
