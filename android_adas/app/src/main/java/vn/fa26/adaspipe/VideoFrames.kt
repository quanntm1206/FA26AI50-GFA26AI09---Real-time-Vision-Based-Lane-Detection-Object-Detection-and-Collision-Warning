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

    private fun convert(img: Image) {
        val W = img.width; val H = img.height
        val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
        val yb = yP.buffer; val ub = uP.buffer; val vb = vP.buffer
        val yRow = yP.rowStride; val uvRow = uP.rowStride; val uvPix = uP.pixelStride
        val sx = W.toDouble() / outW; val sy = H.toDouble() / outH
        for (y in 0 until outH) {
            val ys0 = (y * sy).toInt(); val ys1 = min(H, maxOf(ys0 + 1, ((y + 1) * sy).toInt()))
            for (x in 0 until outW) {
                val xs0 = (x * sx).toInt(); val xs1 = min(W, maxOf(xs0 + 1, ((x + 1) * sx).toInt()))
                var ysum = 0; var cnt = 0
                for (yy in ys0 until ys1) for (xx in xs0 until xs1) { ysum += yb.get(yy * yRow + xx).toInt() and 0xff; cnt++ }
                val Y = ysum.toDouble() / cnt
                val cx = (xs0 + xs1) / 4; val cy = (ys0 + ys1) / 4
                val U = (ub.get(cy * uvRow + cx * uvPix).toInt() and 0xff) - 128.0
                val V = (vb.get(cy * uvRow + cx * uvPix).toInt() and 0xff) - 128.0
                // limited range; BT.709 when the track says so (A73 LaneTeach: color-standard 1), else BT.601
                val c = 1.164 * (Y - 16)
                val r = (c + (if (bt709) 1.793 else 1.596) * V).roundToInt().coerceIn(0, 255)
                val g = (c - (if (bt709) 0.213 else 0.392) * U - (if (bt709) 0.533 else 0.813) * V).roundToInt().coerceIn(0, 255)
                val b = (c + (if (bt709) 2.112 else 2.017) * U).roundToInt().coerceIn(0, 255)
                argb[y * outW + x] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        bitmap.setPixels(argb, 0, outW, 0, 0, outW, outH)
    }

    fun close() {
        try { codec.stop() } catch (_: Exception) {}
        codec.release(); ex.release()
    }
}
