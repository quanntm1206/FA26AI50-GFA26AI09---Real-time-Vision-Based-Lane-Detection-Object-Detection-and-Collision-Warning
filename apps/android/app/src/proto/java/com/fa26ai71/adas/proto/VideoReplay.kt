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
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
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
            val reader = ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 3)
            val imageQueue = ArrayBlockingQueue<Image>(1)
            val readerHandler = Handler(thread!!.looper)
            reader.setOnImageAvailableListener({ r ->
                try {
                    val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                    val old = imageQueue.poll()
                    old?.close()
                    if (!imageQueue.offer(img)) img.close()
                } catch (t: Throwable) {
                    Log.e("AdasProto", "ImageReader listener", t)
                }
            }, readerHandler)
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
                    try {
                        codec.releaseOutputBuffer(outIndex, render)
                        if (render) {
                            val img = imageQueue.poll(80, TimeUnit.MILLISECONDS)
                            if (img != null) {
                                img.use { image ->
                                    val bmp = yuvToBitmap(image) ?: return@use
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
                        }
                    } catch (t: Throwable) {
                        Log.e("AdasProto", "release/decode frame", t)
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            }
            while (true) {
                val leftover = imageQueue.poll() ?: break
                leftover.close()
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
            Log.e("AdasProto", "yuvToBitmap", t)
            null
        }
    }
}
