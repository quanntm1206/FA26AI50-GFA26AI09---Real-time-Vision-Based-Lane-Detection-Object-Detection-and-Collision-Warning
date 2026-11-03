package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

data class StreamStats(
    val connected: Boolean,
    val sentFps: Double,
    val dropped: Long,
    val seq: Int,
)

class StreamSender(
    private val host: String,
    private val port: Int,
    private val sessionId: String,
    private val deviceLabel: String,
    private val source: String,
    private val cameraProfile: JSONObject?,
    private val fpsHint: Double,
) {
    private val queue = ArrayBlockingQueue<ByteArray>(2)
    private val running = AtomicBoolean(false)
    private val dropped = AtomicLong(0)
    private val seq = AtomicInteger(0)
    private val sentWindow = AtomicInteger(0)
    private val connected = AtomicBoolean(false)
    private var thread: Thread? = null
    private var lastFpsTs = System.nanoTime()
    private var lastFps = 0.0

    fun start() {
        if (running.getAndSet(true)) return
        thread = Thread({ loop() }, "proto-stream").also { it.isDaemon = true; it.start() }
    }

    fun stop() {
        running.set(false)
        queue.offer(ByteArray(0))
        thread?.join(1000)
        thread = null
    }

    fun stats(): StreamStats = StreamStats(connected.get(), lastFps, dropped.get(), seq.get())

    fun offerFrame(jpeg: ByteArray, frameId: Long, w: Int, h: Int, tNs: Long) {
        val header = JSONObject()
            .put("type", "frame")
            .put("session", sessionId)
            .put("seq", seq.incrementAndGet())
            .put("t_ns", tNs)
            .put("frame_id", frameId)
            .put("w", w)
            .put("h", h)
        enqueue(ProtocolEncoder.encode(header, jpeg))
    }

    fun offerSensor(gps: JSONArray, imu: JSONArray, tNs: Long) {
        val header = JSONObject()
            .put("type", "sensor")
            .put("session", sessionId)
            .put("seq", seq.incrementAndGet())
            .put("t_ns", tNs)
            .put("gps", gps)
            .put("imu", imu)
        enqueue(ProtocolEncoder.encode(header, ByteArray(0)))
    }

    private fun enqueue(msg: ByteArray) {
        if (!queue.offer(msg)) {
            queue.poll()
            dropped.incrementAndGet()
            if (!queue.offer(msg)) dropped.incrementAndGet()
        }
    }

    private fun loop() {
        var socket: Socket? = null
        var out: BufferedOutputStream? = null
        try {
            val s = Socket()
            s.connect(InetSocketAddress(host, port), 3000)
            s.tcpNoDelay = true
            socket = s
            out = BufferedOutputStream(s.getOutputStream(), 1 shl 16)
            connected.set(true)
            val hello = JSONObject()
                .put("type", "hello")
                .put("session", sessionId)
                .put("seq", seq.incrementAndGet())
                .put("t_ns", android.os.SystemClock.elapsedRealtimeNanos())
                .put("device", deviceLabel)
                .put("camera", cameraProfile ?: JSONObject.NULL)
                .put("source", source)
                .put("fps_hint", fpsHint)
            out!!.write(ProtocolEncoder.encode(hello))
            out!!.flush()
            while (running.get()) {
                val msg = queue.take()
                if (!running.get()) break
                if (msg.isEmpty()) continue
                out!!.write(msg)
                out!!.flush()
                sentWindow.incrementAndGet()
                val now = System.nanoTime()
                if (now - lastFpsTs >= 1_000_000_000L) {
                    lastFps = sentWindow.getAndSet(0) / ((now - lastFpsTs) / 1e9)
                    lastFpsTs = now
                }
            }
            val bye = JSONObject()
                .put("type", "bye")
                .put("session", sessionId)
                .put("seq", seq.incrementAndGet())
                .put("t_ns", android.os.SystemClock.elapsedRealtimeNanos())
            out!!.write(ProtocolEncoder.encode(bye))
            out!!.flush()
        } catch (_: Exception) {
            connected.set(false)
        } finally {
            connected.set(false)
            runCatching { out?.close() }
            runCatching { socket?.close() }
        }
    }
}
