package com.fa26ai71.adas.proto

import com.fa26ai71.adas.core.LatestFrameMailbox
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread

class PcStreamDrainTest {
    @Test
    fun readerNeverBlocksOnSlowConsumer() {
        val pin = PipedInputStream(1 shl 20)
        val pout = PipedOutputStream(pin)
        val mailbox = LatestFrameMailbox<ByteArray>()
        val running = AtomicBoolean(true)
        val framesSeen = AtomicInteger(0)
        val drainDone = CountDownLatch(1)

        val reader = thread(name = "test-pc-drain", isDaemon = true) {
            try {
                PcStreamDrain.run(
                    input = pin,
                    running = { running.get() },
                    onFrame = { _, payload ->
                        framesSeen.incrementAndGet()
                        mailbox.offer(payload)
                    },
                    onSensor = {},
                )
            } finally {
                drainDone.countDown()
            }
        }

        val consumer = thread(name = "test-pc-slow", isDaemon = true) {
            while (running.get()) {
                Thread.sleep(80)
                mailbox.pollLatest()
            }
        }

        val payload = ByteArray(256) { 7 }
        val writeStarted = System.nanoTime()
        repeat(200) { i ->
            val header = JSONObject().put("type", "frame").put("frame_id", i)
            pout.write(ProtocolEncoder.encode(header, payload))
        }
        pout.flush()
        val writeMs = (System.nanoTime() - writeStarted) / 1e6
        assertTrue("write took ${writeMs}ms", writeMs < 3000.0)

        val deadline = System.currentTimeMillis() + 2000
        while (framesSeen.get() < 200 && System.currentTimeMillis() < deadline) {
            Thread.sleep(10)
        }
        assertEquals(200, framesSeen.get())
        assertTrue("expected drops from 1-slot mailbox, got ${mailbox.droppedCount}", mailbox.droppedCount > 0)

        running.set(false)
        pout.close()
        pin.close()
        assertTrue(drainDone.await(3, TimeUnit.SECONDS))
        reader.join(1000)
        consumer.join(1000)
    }

    @Test
    fun sensorGpsKeysMatchPhoneSim() {
        val speeds = ArrayList<Double>()
        val header = JSONObject()
            .put("type", "sensor")
            .put(
                "gps",
                JSONArray().put(
                    JSONObject()
                        .put("t_ns", 1_000_000_000L)
                        .put("speed_mps", 18.5)
                        .put("speed_acc_mps", 0.2)
                        .put("lat", 10.0)
                        .put("lon", 106.0),
                ),
            )
            .put(
                "imu",
                JSONArray().put(
                    JSONObject()
                        .put("t_ns", 1_000_000_100L)
                        .put("sensor", "accel")
                        .put("x", 0.1)
                        .put("y", 0.2)
                        .put("z", 9.8),
                ),
            )
        var imu = 0
        PcStreamDrain.applySensor(
            header,
            onGps = { speed, acc, tNs ->
                assertEquals(18.5, speed, 1e-9)
                assertEquals(0.2, acc!!, 1e-9)
                assertEquals(1_000_000_000L, tNs)
                speeds += speed
            },
            onImu = { sensor, _, _, _, _ ->
                assertEquals("accel", sensor)
                imu++
            },
        )
        assertEquals(1, speeds.size)
        assertEquals(1, imu)
    }
}
