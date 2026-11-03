package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Log
import com.fa26ai71.adas.core.LatestFrameMailbox
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

data class PcFrame(val bitmap: Bitmap, val tNs: Long)

data class PcStreamStats(
    val connected: Boolean,
    val rxFps: Double,
    val procFps: Double,
    val dropped: Long,
)

/** Listen for PC→phone ADAS framed stream; reader always drains, inference takes latest frame. */
class PcStreamReceiver(
    private val port: Int,
    private val onFrame: (Bitmap, Long) -> Unit,
    private val onGps: (Double, Double?, Long) -> Unit,
    private val onImu: (String, Float, Float, Float, Long) -> Unit = { _, _, _, _, _ -> },
    private val onStatus: (String) -> Unit,
) {
    private val running = AtomicBoolean(false)
    private val connected = AtomicBoolean(false)
    private val mailbox = LatestFrameMailbox<PcFrame>()
    private val rxCount = AtomicLong(0)
    private val procCount = AtomicLong(0)
    private val rxWindowStart = AtomicLong(0)
    private val procWindowStart = AtomicLong(0)
    private val rxFps = AtomicReference(0.0)
    private val procFps = AtomicReference(0.0)

    private var serverThread: Thread? = null
    private var consumerThread: Thread? = null
    private var server: ServerSocket? = null
    @Volatile private var clientSocket: Socket? = null

    fun droppedCount(): Long = mailbox.droppedCount

    fun stats(): PcStreamStats = PcStreamStats(
        connected = connected.get(),
        rxFps = rxFps.get(),
        procFps = procFps.get(),
        dropped = mailbox.droppedCount,
    )

    fun start() {
        if (running.getAndSet(true)) return
        rxWindowStart.set(SystemClock.elapsedRealtime())
        procWindowStart.set(SystemClock.elapsedRealtime())
        consumerThread = Thread({ consumeLoop() }, "proto-pc-infer").also { it.isDaemon = true; it.start() }
        serverThread = Thread({ acceptLoop() }, "proto-pc-listen").also { it.isDaemon = true; it.start() }
    }

    fun stop() {
        running.set(false)
        connected.set(false)
        runCatching { clientSocket?.close() }
        runCatching { server?.close() }
        serverThread?.join(1500)
        consumerThread?.join(1500)
        serverThread = null
        consumerThread = null
        server = null
        clientSocket = null
        mailbox.pollLatest()
    }

    private fun acceptLoop() {
        try {
            val ss = ServerSocket(port)
            server = ss
            onStatus("listening :$port")
            while (running.get()) {
                val sock = try {
                    ss.accept()
                } catch (_: Exception) {
                    break
                }
                sock.tcpNoDelay = true
                sock.soTimeout = 0
                clientSocket = sock
                connected.set(true)
                onStatus("client ${sock.inetAddress.hostAddress}")
                try {
                    readClient(sock)
                } catch (t: Throwable) {
                    Log.e("AdasProto", "PcStreamReceiver client", t)
                    onStatus("client error: ${t.message}")
                } finally {
                    connected.set(false)
                    runCatching { sock.close() }
                    if (clientSocket === sock) clientSocket = null
                    if (running.get()) onStatus("listening :$port")
                }
            }
        } catch (t: Throwable) {
            Log.e("AdasProto", "PcStreamReceiver.accept", t)
            onStatus("listen failed: ${t.message}")
        } finally {
            running.set(false)
            connected.set(false)
        }
    }

    private fun readClient(sock: Socket) {
        PcStreamDrain.run(
            input = sock.getInputStream(),
            running = { running.get() && !sock.isClosed },
            onFrame = frame@{ header, payload ->
                noteRx()
                val bmp = try {
                    BitmapFactory.decodeByteArray(payload, 0, payload.size)
                } catch (t: Throwable) {
                    Log.e("AdasProto", "pc jpeg", t)
                    null
                } ?: return@frame
                val tNs = header.optLong("t_ns", SystemClock.elapsedRealtimeNanos())
                mailbox.offer(PcFrame(bmp, tNs))
            },
            onSensor = { header ->
                PcStreamDrain.applySensor(
                    header,
                    onGps = onGps,
                    onImu = onImu,
                )
            },
            onOther = { header, _ ->
                when (header.optString("type")) {
                    "hello" -> onStatus("hello session=" + header.optString("session"))
                    "bye" -> onStatus("bye")
                }
            },
            onProtocolError = { e ->
                Log.e("AdasProto", "protocol", e)
            },
        )
    }

    private fun consumeLoop() {
        while (running.get()) {
            val frame = mailbox.pollLatest()
            if (frame == null) {
                try {
                    Thread.sleep(5)
                } catch (_: InterruptedException) {
                    break
                }
                continue
            }
            try {
                onFrame(frame.bitmap, frame.tNs)
                noteProc()
            } catch (t: Throwable) {
                Log.e("AdasProto", "pc onFrame", t)
            }
        }
    }

    private fun noteRx() {
        val n = rxCount.incrementAndGet()
        val now = SystemClock.elapsedRealtime()
        val start = rxWindowStart.get()
        if (now - start >= 1000L) {
            rxFps.set(n * 1000.0 / (now - start).coerceAtLeast(1))
            rxCount.set(0)
            rxWindowStart.set(now)
        }
    }

    private fun noteProc() {
        val n = procCount.incrementAndGet()
        val now = SystemClock.elapsedRealtime()
        val start = procWindowStart.get()
        if (now - start >= 1000L) {
            procFps.set(n * 1000.0 / (now - start).coerceAtLeast(1))
            procCount.set(0)
            procWindowStart.set(now)
        }
    }
}
