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
    private val onFrame: (Bitmap, Long, Long) -> Unit, // bitmap, tNs wall, videoMs
) {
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

            while (running.get()) {
                if (!inDone) {
                    val inIndex = dec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val buf = dec.getInputBuffer(inIndex)!!
                        val sample = extractor.readSampleData(buf, 0)
                        if (sample < 0) {
                            dec.queueInputBuffer(
                                inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inDone = true
                        } else {
                            val pts = extractor.sampleTime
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
                                if (sleepNs > 1_000_000L) {
                                    try {
                                        Thread.sleep(sleepNs / 1_000_000L)
                                    } catch (_: InterruptedException) {
                                    }
                                }
                                val videoMs = (ptsUs - startPtsUs) / 1000L
                                val deliver = VideoReplayPace.shouldDeliverFrame(busy.get())
                                if (deliver) {
                                    var image: Image? = null
                                    try {
                                        image = dec.getOutputImage(outIndex)
                                        if (image != null) {
                                            val bmp = yuvToBitmap(image)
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

    private fun yuvToBitmap(image: Image): Bitmap? {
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
