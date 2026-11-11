package com.fa26ai71.adas.proto

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Decode MP4 via MediaCodec ByteBuffer output (no Surface / ImageReader).
 * COLOR_FormatYUV420Flexible -> MediaCodec.getOutputImage -> NV21 -> Bitmap.
 * Paced in real time; drops delivery when the consumer is still busy; always
 * releases codec buffers/images.
 */
class VideoReplay(
    private val context: Context,
    private val uri: Uri,
    /** true = YuvToArgb direct (default); false = old NV21 -> JPEG q90 -> decode path (headless yuv_path=jpeg). */
    private val directYuv: Boolean = true,
    /** Restart from the first frame at end of clip (headless runs longer than the clip); pts keep increasing. */
    private val loop: Boolean = false,
    /** First N delivered frames: also run the JPEG path and append per-channel mean |diff| to [compareOut] (no pixels saved). */
    private val compareFrames: Int = 0,
    private val compareOut: java.io.File? = null,
    /** false = no real-time pacing (headless replay_pace=every_frame: the consumer blocks, so no frame is dropped). */
    private val realtime: Boolean = true,
    /** Called once on the decoder thread when the clip ends without looping (end of stream). */
    private val onEos: (() -> Unit)? = null,
    /** app_fps_protocol_v1 L2: null = convert every deliverable frame (old); else convert only when this returns true. */
    private val wantFrame: (() -> Boolean)? = null,
    private val onFrame: (Bitmap, Long, Long) -> Unit, // bitmap, tNs wall, videoMs
) {
    /** EMA of the YUV -> Bitmap conversion time (ms), NaN before the first frame; read by [wantFrame] callers. */
    @Volatile var convertEmaMs = Double.NaN
        private set
    /** Decoded frames not converted because [wantFrame] said no. */
    @Volatile var skippedConversions = 0L
        private set
    private val running = AtomicBoolean(false)
    private var thread: HandlerThread? = null
    private val busy = AtomicBoolean(false)

    fun start() {
        if (running.getAndSet(true)) return
        val ht = HandlerThread("proto-video").also { it.start(); thread = it }
        Handler(ht.looper).post { decodeLoop() }
    }

    fun stop() {
        running.set(false)
        thread?.quitSafely()
        thread = null
    }

    private fun decodeLoop() {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var track = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    track = i
                    format = f
                    break
                }
            }
            if (track < 0 || format == null) {
                Log.e("AdasProto", "replay: no video track")
                return
            }
            extractor.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val width = format.getInteger(MediaFormat.KEY_WIDTH)
            val height = format.getInteger(MediaFormat.KEY_HEIGHT)
            val fps = readFrameRate(format)
            Log.i("AdasProto", "replay: opened ${width}x${height} $fps")

            format.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
            )
            val dec = MediaCodec.createDecoderByType(mime).also { codec = it }
            // null Surface -> ByteBuffer / Image output (avoids ImageReader looper deadlock)
            dec.configure(format, null, null, 0)
            dec.start()

            val info = MediaCodec.BufferInfo()
            var inDone = false
            val startWall = System.nanoTime()
            var startPtsUs = -1L
            var decodedFrames = 0
            var ptsOffsetUs = 0L
            var lastInPtsUs = 0L
            var inFrameUs = 33_333L
            var loopLenUs = 0L

            while (running.get()) {
                if (!inDone) {
                    val inIndex = dec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val buf = dec.getInputBuffer(inIndex)!!
                        val sample = extractor.readSampleData(buf, 0)
                        if (sample < 0 && loop && lastInPtsUs > 0) {
                            // wrap: next input continues one frame after the last pts
                            if (loopLenUs == 0L) loopLenUs = lastInPtsUs - ptsOffsetUs + inFrameUs
                            ptsOffsetUs = lastInPtsUs + inFrameUs
                            extractor.seekTo(0, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                            dec.queueInputBuffer(inIndex, 0, 0, lastInPtsUs, 0)
                            Log.i("AdasProto", "replay: loop, pts offset ${ptsOffsetUs / 1000} ms")
                        } else if (sample < 0) {
                            dec.queueInputBuffer(
                                inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inDone = true
                        } else {
                            val pts = extractor.sampleTime + ptsOffsetUs
                            if (pts > lastInPtsUs) inFrameUs = (pts - lastInPtsUs).coerceIn(1_000L, 200_000L).takeIf { lastInPtsUs > 0 } ?: inFrameUs
                            lastInPtsUs = pts
                            dec.queueInputBuffer(inIndex, 0, sample, pts, 0)
                            extractor.advance()
                        }
                    }
                }

                when (val outIndex = dec.dequeueOutputBuffer(info, 10_000)) {
                    MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                    MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val of = dec.outputFormat
                        Log.i("AdasProto", "replay: output format $of")
                    }
                    else -> if (outIndex >= 0) {
                        try {
                            val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                            if (info.size > 0) {
                                val ptsUs = info.presentationTimeUs
                                if (startPtsUs < 0) startPtsUs = ptsUs
                                val sleepNs = VideoReplayPace.sleepNs(
                                    startWall, startPtsUs, ptsUs, System.nanoTime(),
                                )
                                if (realtime && sleepNs > 1_000_000L) {
                                    try {
                                        Thread.sleep(sleepNs / 1_000_000L)
                                    } catch (_: InterruptedException) {
                                    }
                                }
                                // looped clip: video time (GPS lookup) wraps, pacing keeps the continuous pts
                                val videoMs = (if (loopLenUs > 0) (ptsUs - startPtsUs) % loopLenUs else ptsUs - startPtsUs) / 1000L
                                var deliver = VideoReplayPace.shouldDeliverFrame(busy.get())
                                if (deliver && wantFrame != null && !wantFrame.invoke()) {
                                    deliver = false
                                    skippedConversions++
                                }
                                if (deliver) {
                                    var image: Image? = null
                                    try {
                                        image = dec.getOutputImage(outIndex)
                                        if (image != null) {
                                            val c0 = System.nanoTime()
                                            val bmp = PerfStages.time("video_convert") { yuvToBitmap(image) }
                                            convertEmaMs = ReplayGate.ema(convertEmaMs, (System.nanoTime() - c0) / 1e6)
                                            if (bmp != null) {
                                                if (VideoReplayPace.shouldLogDecodedFrame(decodedFrames)) {
                                                    Log.i(
                                                        "AdasProto",
                                                        "replay: frame#$decodedFrames ${bmp.width}x${bmp.height} videoMs=$videoMs",
                                                    )
                                                }
                                                decodedFrames++
                                                busy.set(true)
                                                try {
                                                    onFrame(bmp, System.nanoTime(), videoMs)
                                                } catch (t: Throwable) {
                                                    Log.e("AdasProto", "replay: onFrame", t)
                                                } finally {
                                                    busy.set(false)
                                                }
                                            } else {
                                                decodedFrames++
                                            }
                                        }
                                    } catch (t: Throwable) {
                                        Log.e("AdasProto", "replay: getOutputImage/convert", t)
                                    } finally {
                                        try {
                                            image?.close()
                                        } catch (_: Throwable) {
                                        }
                                    }
                                } else if (VideoReplayPace.shouldLogDecodedFrame(decodedFrames)) {
                                    Log.i("AdasProto", "replay: drop frame#$decodedFrames (busy)")
                                    decodedFrames++
                                } else {
                                    decodedFrames++
                                }
                            }
                            // Always release; never render to a Surface
                            dec.releaseOutputBuffer(outIndex, false)
                            if (eos) {
                                Log.i("AdasProto", "replay: EOS frames=$decodedFrames")
                                runCatching { onEos?.invoke() }
                                break
                            }
                        } catch (t: Throwable) {
                            Log.e("AdasProto", "replay: output buffer", t)
                            try {
                                dec.releaseOutputBuffer(outIndex, false)
                            } catch (_: Throwable) {
                            }
                        }
                    }
                }
            }
            Log.i("AdasProto", "replay: stopped frames=$decodedFrames")
        } catch (t: Throwable) {
            Log.e("AdasProto", "replay: decodeLoop", t)
        } finally {
            try {
                codec?.stop()
            } catch (_: Throwable) {
            }
            try {
                codec?.release()
            } catch (_: Throwable) {
            }
            extractor.release()
            running.set(false)
        }
    }

    private fun readFrameRate(format: MediaFormat): String {
        return try {
            if (!format.containsKey(MediaFormat.KEY_FRAME_RATE)) return "?"
            try {
                val f = format.getFloat(MediaFormat.KEY_FRAME_RATE)
                if (f == f.toInt().toFloat()) f.toInt().toString() else f.toString()
            } catch (_: ClassCastException) {
                format.getInteger(MediaFormat.KEY_FRAME_RATE).toString()
            }
        } catch (_: Throwable) {
            "?"
        }
    }

    private var yBuf = ByteArray(0)
    private var uBuf = ByteArray(0)
    private var vBuf = ByteArray(0)
    private var argbBuf = IntArray(0)

    private fun planeBytes(buf: java.nio.ByteBuffer, old: ByteArray): ByteArray {
        val n = buf.remaining()
        val dst = if (old.size == n) old else ByteArray(n)
        buf.get(dst)
        return dst
    }

    private var compared = 0

    private fun yuvToBitmap(image: Image): Bitmap? {
        val out = if (directYuv) yuvToBitmapDirect(image) else yuvToBitmapJpeg(image)
        if (out != null && compared < compareFrames && compareOut != null) {
            compared++
            // the plane buffers were consumed: rewind them for the second conversion
            image.planes.forEach { it.buffer.rewind() }
            val other = if (directYuv) yuvToBitmapJpeg(image) else yuvToBitmapDirect(image)
            if (other != null && other.width == out.width && other.height == out.height) {
                val n = out.width * out.height
                val a = IntArray(n).also { out.getPixels(it, 0, out.width, 0, 0, out.width, out.height) }
                val b = IntArray(n).also { other.getPixels(it, 0, other.width, 0, 0, other.width, other.height) }
                var r = 0L; var g = 0L; var bl = 0L; var mx = 0
                for (i in 0 until n) {
                    val dr = kotlin.math.abs(((a[i] shr 16) and 0xff) - ((b[i] shr 16) and 0xff))
                    val dg = kotlin.math.abs(((a[i] shr 8) and 0xff) - ((b[i] shr 8) and 0xff))
                    val db = kotlin.math.abs((a[i] and 0xff) - (b[i] and 0xff))
                    r += dr; g += dg; bl += db; mx = maxOf(mx, dr, dg, db)
                }
                if (!compareOut.exists()) compareOut.writeText("frame,mad_r,mad_g,mad_b,max_abs\n")
                compareOut.appendText("%d,%.3f,%.3f,%.3f,%d\n".format(java.util.Locale.US, compared, r.toDouble() / n, g.toDouble() / n, bl.toDouble() / n, mx))
                other.recycle()
            }
        }
        return out
    }

    private fun yuvToBitmapDirect(image: Image): Bitmap? {
        return try {
            val crop = image.cropRect
            val p = image.planes
            yBuf = planeBytes(p[0].buffer, yBuf)
            uBuf = planeBytes(p[1].buffer, uBuf)
            vBuf = planeBytes(p[2].buffer, vBuf)
            val w = crop.width()
            val h = crop.height()
            if (argbBuf.size != w * h) argbBuf = IntArray(w * h)
            YuvToArgb.convert(
                yBuf, p[0].rowStride, p[0].pixelStride, uBuf, p[1].rowStride, p[1].pixelStride,
                vBuf, p[2].rowStride, p[2].pixelStride, crop.left, crop.top, w, h, argbBuf,
            )
            // new Bitmap per frame: the frame may still be referenced downstream after onFrame returns
            Bitmap.createBitmap(argbBuf, w, h, Bitmap.Config.ARGB_8888)
        } catch (t: Throwable) {
            Log.e("AdasProto", "replay: yuvToBitmapDirect", t)
            null
        }
    }

    private fun yuvToBitmapJpeg(image: Image): Bitmap? {
        return try {
            val crop = image.cropRect
            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]
            val y = ByteArray(yPlane.buffer.remaining()).also { yPlane.buffer.get(it) }
            val u = ByteArray(uPlane.buffer.remaining()).also { uPlane.buffer.get(it) }
            val v = ByteArray(vPlane.buffer.remaining()).also { vPlane.buffer.get(it) }
            val nv21 = Yuv420ToNv21.convert(
                width = image.width,
                height = image.height,
                y = y,
                yRowStride = yPlane.rowStride,
                yPixelStride = yPlane.pixelStride,
                u = u,
                uRowStride = uPlane.rowStride,
                uPixelStride = uPlane.pixelStride,
                v = v,
                vRowStride = vPlane.rowStride,
                vPixelStride = vPlane.pixelStride,
                cropLeft = crop.left,
                cropTop = crop.top,
                cropRight = crop.right,
                cropBottom = crop.bottom,
            )
            val outW = crop.width()
            val outH = crop.height()
            val yuv = YuvImage(nv21, ImageFormat.NV21, outW, outH, null)
            val out = ByteArrayOutputStream()
            yuv.compressToJpeg(Rect(0, 0, outW, outH), 90, out)
            val bytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (t: Throwable) {
            Log.e("AdasProto", "replay: yuvToBitmap", t)
            null
        }
    }
}
