package com.fa26ai71.adas.proto

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/** Decode MP4 to latest YUV/Bitmap frames, paced in real time; drop when busy. */
class VideoReplay(
    private val context: Context,
    private val uri: Uri,
    private val onFrame: (Bitmap, Long, Long) -> Unit, // bitmap, tNs wall, videoMs
) {
    private val running = AtomicBoolean(false)
    private var thread: HandlerThread? = null
    private val busy = AtomicBoolean(false)
    private val latest = AtomicReference<Bitmap?>()

    fun start() {
        if (running.getAndSet(true)) return
        val ht = HandlerThread("proto-video").also { it.start(); thread = it }
        Handler(ht.looper).post { decodeLoop() }
    }

    fun stop() {
        running.set(false)
        thread?.quitSafely()
        thread = null
        latest.getAndSet(null)?.recycle()
    }

    private fun decodeLoop() {
        val extractor = MediaExtractor()
        try {
            // SAF content:// URIs: prefer MediaExtractor.setDataSource(context, uri, null)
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
            if (track < 0 || format == null) return
            extractor.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val width = format.getInteger(MediaFormat.KEY_WIDTH)
            val height = format.getInteger(MediaFormat.KEY_HEIGHT)
            val reader = ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 2)
            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, reader.surface, null, 0)
            codec.start()
            val info = MediaCodec.BufferInfo()
            var inDone = false
            val startWall = System.nanoTime()
            var startPtsUs = -1L
            while (running.get()) {
                if (!inDone) {
                    val inIndex = codec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val buf = codec.getInputBuffer(inIndex)!!
                        val sample = extractor.readSampleData(buf, 0)
                        if (sample < 0) {
                            codec.queueInputBuffer(inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inDone = true
                        } else {
                            val pts = extractor.sampleTime
                            codec.queueInputBuffer(inIndex, 0, sample, pts, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIndex = codec.dequeueOutputBuffer(info, 10_000)
                if (outIndex >= 0) {
                    val ptsUs = info.presentationTimeUs
                    if (startPtsUs < 0) startPtsUs = ptsUs
                    val videoMs = (ptsUs - startPtsUs) / 1000.0
                    val targetWall = startWall + (ptsUs - startPtsUs) * 1000L
                    val sleepNs = targetWall - System.nanoTime()
                    if (sleepNs > 1_000_000L) {
                        try { Thread.sleep(sleepNs / 1_000_000L) } catch (_: InterruptedException) {}
                    }
                    val render = !busy.get()
                    codec.releaseOutputBuffer(outIndex, render)
                    if (render) {
                        reader.acquireLatestImage()?.use { img ->
                            val bmp = yuvToBitmap(img) ?: return@use
                            busy.set(true)
                            try {
                                onFrame(bmp, System.nanoTime(), videoMs.toLong())
                            } catch (t: Throwable) {
                                Log.e("AdasProto", "video onFrame", t)
                            } finally {
                                busy.set(false)
                            }
                        }
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            }
            codec.stop(); codec.release(); reader.close()
        } catch (t: Throwable) {
            Log.e("AdasProto", "VideoReplay.decodeLoop", t)
        } finally {
            extractor.release()
            running.set(false)
        }
    }

    private fun yuvToBitmap(image: Image): Bitmap? {
        return try {
            val yBuffer = image.planes[0].buffer
            val uBuffer = image.planes[1].buffer
            val vBuffer = image.planes[2].buffer
            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()
            val nv21 = ByteArray(ySize + uSize + vSize)
            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)
            val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
            val out = ByteArrayOutputStream()
            yuv.compressToJpeg(Rect(0, 0, image.width, image.height), 90, out)
            val bytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (t: Throwable) {
            Log.e("AdasProto", "yuvToBitmap", t)
            null
        }
    }
}
