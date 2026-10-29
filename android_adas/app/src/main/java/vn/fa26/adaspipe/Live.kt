package vn.fa26.adaspipe

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.view.Surface
import android.view.View
import java.util.Locale

/**
 * Live mode, display side: plays the LaneTeach MP4 straight to a Surface at real-time pace (hardware decode,
 * like a camera preview at 30 fps). [videoMsNow] is the video time currently on screen; [wallNsFor] maps a video time
 * back to the wall clock moment that frame was shown, so detection latency = result time - shown time.
 */
class SurfacePlayer(path: String, private val surface: Surface, private val startMs: Long, private val maxMs: Long?) {
    private val ex = MediaExtractor().apply { setDataSource(path) }
    private val track = (0 until ex.trackCount).first { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)!!.startsWith("video/") }
    @Volatile var running = true
        private set
    @Volatile private var wall0 = 0L
    var shown = 0
        private set

    fun videoMsNow(): Long = if (wall0 == 0L) startMs else startMs + (System.nanoTime() - wall0) / 1_000_000
    fun wallNsFor(videoMs: Long): Long = wall0 + (videoMs - startMs) * 1_000_000

    fun start() = Thread({ loop() }, "player").apply { start() }

    private fun loop() {
        ex.selectTrack(track)
        val fmt = ex.getTrackFormat(track)
        if (startMs > 0) ex.seekTo(startMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        val codec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
        codec.configure(fmt, surface, null, 0)
        codec.start()
        val info = MediaCodec.BufferInfo()
        var inDone = false
        try {
            while (running) {
                if (!inDone) {
                    val ii = codec.dequeueInputBuffer(5_000)
                    if (ii >= 0) {
                        val n = ex.readSampleData(codec.getInputBuffer(ii)!!, 0)
                        if (n < 0) { codec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); inDone = true }
                        else { codec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0); ex.advance() }
                    }
                }
                val oi = codec.dequeueOutputBuffer(info, 5_000)
                if (oi < 0) continue
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                val pts = info.presentationTimeUs / 1000
                if (pts < startMs) { codec.releaseOutputBuffer(oi, false); continue }
                if (maxMs != null && pts > startMs + maxMs) { codec.releaseOutputBuffer(oi, false); break }
                if (wall0 == 0L) wall0 = System.nanoTime()
                val wait = wallNsFor(pts) - System.nanoTime()
                if (wait > 0) Thread.sleep(wait / 1_000_000, (wait % 1_000_000).toInt())
                codec.releaseOutputBuffer(oi, true)
                shown++
            }
        } finally {
            running = false
            codec.stop(); codec.release(); ex.release()
        }
    }
}

/**
 * Transparent overlay: latest result drawn over the playing video (frame coordinates fW x fH scaled to the view).
 * E4b-B display interpolation ([clock] set): redrawn every vsync, each box moved by its track's velocity (two latest
 * results of the same id, per ms of video time) to the video time on screen, at most [HORIZON_MS] ahead
 * (scripts/17_display_interp.py). Display only: FCW / TTC / lanes stay those of the latest model result.
 */
class OverlayView(ctx: Context, private val fW: Int, private val fH: Int) : View(ctx) {
    private var prev: FrameResult? = null
    @Volatile var result: FrameResult? = null
        set(v) { if (v != null && field != null && v.videoMs != field!!.videoMs) prev = field; field = v }
    @Volatile var status: String = ""
    /** video ms on screen now; null = draw the latest result as is (hold) */
    @Volatile var clock: (() -> Long)? = null

    private fun shown(r: FrameResult): List<DoubleArray> {
        val now = clock?.invoke() ?: return r.objects.map { it.box }
        val p = prev
        val dt = minOf((now - r.videoMs).toDouble(), HORIZON_MS).coerceAtLeast(0.0)
        return r.objects.map { o ->
            val q = if (p != null && r.videoMs > p.videoMs) p.objects.firstOrNull { it.trackId == o.trackId } else null
            if (q == null) o.box
            else DoubleArray(4) { i -> o.box[i] + (o.box[i] - q.box[i]) / (r.videoMs - p!!.videoMs) * dt }
        }
    }
    private val p = Paint().apply { style = Paint.Style.STROKE; isAntiAlias = true }
    private val t = Paint().apply { isAntiAlias = true; textSize = 26f }
    private val block = Paint().apply { color = Color.rgb(60, 60, 60); style = Paint.Style.FILL }
    private val lvl = intArrayOf(Color.rgb(80, 200, 80), Color.rgb(255, 200, 0), Color.rgb(255, 0, 0))

    override fun onDraw(c: Canvas) {
        val r = result ?: return
        val s = width.toFloat() / fW
        val boxes = shown(r)
        // privacy (protocol_e2_phone.json heuristic): grey block on plates (lower half of vehicles) and faces (top quarter of people)
        r.objects.forEachIndexed { i, o ->
            val b = boxes[i].map { (it * s).toFloat() }
            when (o.cls) {
                "car", "truck", "bus", "motorcycle", "bicycle" -> c.drawRect(b[0], (b[1] + b[3]) / 2, b[2], b[3], block)
                "pedestrian", "rider" -> c.drawRect(b[0], b[1], b[2], b[1] + maxOf(4f, (b[3] - b[1]) / 4), block)
            }
        }
        r.lanes.forEachIndexed { i, l ->
            val ego = i == r.egoIdx.first || i == r.egoIdx.second
            p.color = if (ego) Color.rgb(0, 255, 255) else Color.rgb(180, 180, 180); p.strokeWidth = if (ego) 5f else 2f
            for (k in 1 until l.size) c.drawLine((l[k - 1].x * s).toFloat(), (l[k - 1].y * s).toFloat(), (l[k].x * s).toFloat(), (l[k].y * s).toFloat(), p)
        }
        r.objects.forEachIndexed { i, o ->
            val b = boxes[i]
            p.color = if (o.inPath) lvl[o.level] else Color.rgb(160, 160, 160); p.strokeWidth = 3f
            c.drawRect((b[0] * s).toFloat(), (b[1] * s).toFloat(), (b[2] * s).toFloat(), (b[3] * s).toFloat(), p)
            t.color = p.color; t.textSize = 22f
            c.drawText("${o.cls} ${"%.0f".format(o.zM)}m ${o.ttcS?.let { "%.1fs".format(it) } ?: "-"}",
                (b[0] * s).toFloat(), maxOf(20f, (b[1] * s).toFloat() - 6), t)
        }
        c.drawRect(0f, 0f, width.toFloat(), 40f, Paint().apply { color = Color.argb(200, 0, 0, 0) })
        var banner = "LIVE A73 | FCW ${arrayOf("Safe", "Warning", "Critical")[r.fcwLevel]} | L=${r.marking.first} R=${r.marking.second}"
        r.egoSpeed?.let { banner += String.format(Locale.US, " | v=%.0fkm/h", it * 3.6) }
        r.thwS?.let { banner += String.format(Locale.US, " THW=%.1fs", it) }
        if (r.muted) banner += " (FCW muted)"
        t.color = lvl[r.fcwLevel]; t.textSize = 26f
        c.drawText("$banner | $status", 10f, 30f, t)
        if (clock != null) postInvalidateOnAnimation()
    }

    companion object { const val HORIZON_MS = 500.0 }
}
