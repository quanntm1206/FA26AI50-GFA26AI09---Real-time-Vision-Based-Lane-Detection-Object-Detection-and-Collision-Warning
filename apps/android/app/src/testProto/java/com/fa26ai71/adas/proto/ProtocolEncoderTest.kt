package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ProtocolEncoderTest {
    @Test
    fun encodeHelloFrameSensorRoundTrip() {
        val hello = JSONObject()
            .put("type", "hello")
            .put("session", "s1")
            .put("seq", 1)
            .put("t_ns", 123L)
            .put("device", "test")
            .put("camera", JSONObject.NULL)
            .put("source", "camera")
            .put("fps_hint", 10.0)
        val helloBytes = ProtocolEncoder.encode(hello)
        assertTrue(helloBytes[0] == 'A'.code.toByte())
        val (h1, p1) = ProtocolEncoder.decode(helloBytes)
        assertEquals("hello", h1.getString("type"))
        assertEquals(0, p1.size)
        assertEquals(1, h1.getInt("seq"))

        val payload = byteArrayOf(1, 2, 3, 4)
        val frame = JSONObject()
            .put("type", "frame")
            .put("session", "s1")
            .put("seq", 2)
            .put("t_ns", 456L)
            .put("frame_id", 7)
            .put("w", 640)
            .put("h", 360)
        val frameBytes = ProtocolEncoder.encode(frame, payload)
        val buf = ByteBuffer.wrap(frameBytes).order(ByteOrder.BIG_ENDIAN)
        buf.position(4)
        val headerLen = buf.int
        val payloadLen = buf.int
        assertEquals(payload.size, payloadLen)
        assertTrue(headerLen > 0)
        val (h2, p2) = ProtocolEncoder.decode(frameBytes)
        assertEquals("frame", h2.getString("type"))
        assertArrayEquals(payload, p2)

        val sensor = JSONObject()
            .put("type", "sensor")
            .put("session", "s1")
            .put("seq", 3)
            .put("t_ns", 789L)
            .put("gps", JSONArray())
            .put("imu", JSONArray().put(JSONObject().put("sensor", "accel").put("x", 1.0)))
        val (h3, p3) = ProtocolEncoder.decode(ProtocolEncoder.encode(sensor))
        assertEquals("sensor", h3.getString("type"))
        assertEquals(0, p3.size)
        assertEquals("accel", h3.getJSONArray("imu").getJSONObject(0).getString("sensor"))
    }
}
