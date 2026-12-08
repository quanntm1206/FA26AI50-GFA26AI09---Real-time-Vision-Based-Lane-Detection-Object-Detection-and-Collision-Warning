package vn.fa26.adaspipe

import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Hardware decode of a LaneTeach MP4 on the phone (MediaExtractor + MediaCodec, YUV_420_888 output images), then
 * YUV -> ARGB with a box-filter resize to the processing size (cv2.INTER_AREA analogue). Keeps every k-th decoded
 * frame, k = round(src_fps / fps_out), counted from the first frame at or after `startMs`, like
 * `adas.sources.video_source`. Video time comes from the presentation timestamps.
 */
class VideoFrames(path: String, private val outW: Int, private val outH: Int, fpsOut: Double, private val startMs: Long, private val maxMs: Long?) {
    private val ex = MediaExtractor().apply { setDataSource(path) }
    private val track = (0 until ex.trackCount).first { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)!!.startsWith("video/") }
    val format: MediaFormat = ex.getTrackFormat(track)
    val srcFps = if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) format.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble() else 30.0
    private val step = maxOf(1, (srcFps / fpsOut).roundToInt())
    private val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
    private var inputDone = false
    private var outputDone = false
    private var counted = 0
    private val bt709 = format.containsKey(MediaFormat.KEY_COLOR_STANDARD) &&
        format.getInteger(MediaFormat.KEY_COLOR_STANDARD) == MediaFormat.COLOR_STANDARD_BT709
    val argb = IntArray(outW * outH)
    val bitmap: Bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
    var lastConvertMs = 0.0
        private set

    init {
        ex.selectTrack(track)
        if (startMs > 0) ex.seekTo(startMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, android.media.MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        codec.configure(format, null, null, 0)
        codec.start()
    }

    /** Live mode: decode (without colour conversion) up to the first frame with PTS >= [tMs], convert only that one. */
    fun frameAt(tMs: Long): Long? {
        val info = MediaCodec.BufferInfo()
        while (!outputDone) {
            if (!inputDone) {
                val ii = codec.dequeueInputBuffer(10_000)
                if (ii >= 0) {
                    val n = ex.readSampleData(codec.getInputBuffer(ii)!!, 0)
                    if (n < 0) { codec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); inputDone = true }
                    else { codec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0); ex.advance() }
                }
            }
            val oi = codec.dequeueOutputBuffer(info, 10_000)
            if (oi < 0) continue
            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
            val pts = info.presentationTimeUs / 1000
            if (maxMs != null && pts > startMs + maxMs) { outputDone = true; codec.releaseOutputBuffer(oi, false); break }
            if (info.size > 0 && pts >= tMs) {
                val t0 = System.nanoTime()
                convert(codec.getOutputImage(oi)!!)
                lastConvertMs = (System.nanoTime() - t0) / 1e6
                codec.releaseOutputBuffer(oi, false)
                return pts
            }
            codec.releaseOutputBuffer(oi, false)
        }
        return null
    }

    /** Next kept frame -> video time (ms), with [argb] / [bitmap] filled; null at the end. */
    fun next(): Long? {
        val info = MediaCodec.BufferInfo()
        while (!outputDone) {
            if (!inputDone) {
                val ii = codec.dequeueInputBuffer(10_000)
                if (ii >= 0) {
                    val n = ex.readSampleData(codec.getInputBuffer(ii)!!, 0)
                    if (n < 0) { codec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); inputDone = true }
                    else { codec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0); ex.advance() }
                }
            }
            val oi = codec.dequeueOutputBuffer(info, 10_000)
            if (oi < 0) continue
            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
            val tMs = info.presentationTimeUs / 1000
            var keep = false
            if (info.size > 0 && tMs >= startMs) {
                if (maxMs != null && tMs > startMs + maxMs) { outputDone = true }
                else { keep = counted % step == 0; counted++ }
            }
            if (keep) {
                val img = codec.getOutputImage(oi)!!
                val t0 = System.nanoTime()
                convert(img)
                lastConvertMs = (System.nanoTime() - t0) / 1e6
                codec.releaseOutputBuffer(oi, false)
                return tMs
            }
            codec.releaseOutputBuffer(oi, false)
        }
        return null
    }

    // E4: plane copies + per-row/column box tables, reused across frames. The arithmetic is unchanged; only the
    // per-pixel ByteBuffer.get calls and index maths are gone (75 ms/frame on Tab S9 FE before).
    private var yArr = ByteArray(0); private var uArr = ByteArray(0); private var vArr = ByteArray(0)
    private var tabFor = -1L
    private val xs0 = IntArray(outW); private val xs1 = IntArray(outW); private val cxs = IntArray(outW)
    private val ys0 = IntArray(outH); private val ys1 = IntArray(outH); private val cys = IntArray(outH)
    private val kR = if (bt709) 1.793 else 1.596
    private val kGu = if (bt709) 0.213 else 0.392
    private val kGv = if (bt709) 0.533 else 0.813
    private val kB = if (bt709) 2.112 else 2.017

    private fun copy(buf: java.nio.ByteBuffer, dst: ByteArray): ByteArray {
        val n = buf.limit()  // absolute indexing from 0, as ByteBuffer.get(index) did
        val d = if (dst.size == n) dst else ByteArray(n)
        buf.duplicate().apply { position(0) }.get(d)
        return d
    }

    private fun convert(img: Image) {
        val W = img.width; val H = img.height
        val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
        yArr = copy(yP.buffer, yArr); uArr = copy(uP.buffer, uArr); vArr = copy(vP.buffer, vArr)
        val yRow = yP.rowStride; val uvRow = uP.rowStride; val uvPix = uP.pixelStride
        if (tabFor != (W.toLong() shl 32 or H.toLong())) {
            val sx = W.toDouble() / outW; val sy = H.toDouble() / outH
            for (x in 0 until outW) {
                xs0[x] = (x * sx).toInt(); xs1[x] = min(W, maxOf(xs0[x] + 1, ((x + 1) * sx).toInt())); cxs[x] = (xs0[x] + xs1[x]) / 4
            }
            for (y in 0 until outH) {
                ys0[y] = (y * sy).toInt(); ys1[y] = min(H, maxOf(ys0[y] + 1, ((y + 1) * sy).toInt())); cys[y] = (ys0[y] + ys1[y]) / 4
            }
            tabFor = W.toLong() shl 32 or H.toLong()
        }
        val ya = yArr; val ua = uArr; val va = vArr
        for (y in 0 until outH) {
            val y0 = ys0[y]; val y1 = ys1[y]; val uvBase = cys[y] * uvRow; val o = y * outW
            for (x in 0 until outW) {
                val x0 = xs0[x]; val x1 = xs1[x]
                var ysum = 0
                for (yy in y0 until y1) { val rb = yy * yRow; for (xx in x0 until x1) ysum += ya[rb + xx].toInt() and 0xff }
                val Y = ysum.toDouble() / ((y1 - y0) * (x1 - x0))
                val ci = uvBase + cxs[x] * uvPix
                val U = (ua[ci].toInt() and 0xff) - 128.0
                val V = (va[ci].toInt() and 0xff) - 128.0
                // limited range; BT.709 when the track says so (A73 LaneTeach: color-standard 1), else BT.601
                val c = 1.164 * (Y - 16)
                val r = (c + kR * V).roundToInt().coerceIn(0, 255)
                val g = (c - kGu * U - kGv * V).roundToInt().coerceIn(0, 255)
                val b = (c + kB * U).roundToInt().coerceIn(0, 255)
                argb[o + x] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        bitmap.setPixels(argb, 0, outW, 0, 0, outW, outH)
    }

    fun close() {
        try { codec.stop() } catch (_: Exception) {}
        codec.release(); ex.release()
    }
}
