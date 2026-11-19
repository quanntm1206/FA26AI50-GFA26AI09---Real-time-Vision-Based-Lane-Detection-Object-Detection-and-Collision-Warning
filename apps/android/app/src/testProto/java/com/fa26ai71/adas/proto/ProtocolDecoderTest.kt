package com.fa26ai71.adas.proto

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ProtocolDecoderTest {
    @Test
    fun roundTripWithEncoder() {
        val header = JSONObject().put("type", "frame").put("seq", 7).put("w", 640).put("h", 360)
        val payload = byteArrayOf(9, 8, 7, 6)
        val encoded = ProtocolEncoder.encode(header, payload)
        val dec = ProtocolDecoder()
        dec.feed(encoded)
        val msg = dec.tryRead()!!
        assertEquals("frame", msg.first.getString("type"))
        assertEquals(7, msg.first.getInt("seq"))
        assertArrayEquals(payload, msg.second)
        assertNull(dec.tryRead())
    }

    @Test
    fun partialReadsAcrossChunks() {
        val hello = ProtocolEncoder.encode(JSONObject().put("type", "hello").put("session", "s"))
        val frame = ProtocolEncoder.encode(JSONObject().put("type", "frame").put("frame_id", 1), byteArrayOf(1, 2, 3))
        val all = hello + frame
        val dec = ProtocolDecoder()
        // feed one byte at a time for first message
        for (i in hello.indices) {
            assertNull(dec.tryRead())
            dec.feed(byteArrayOf(all[i]))
        }
        val m1 = dec.tryRead()!!
        assertEquals("hello", m1.first.getString("type"))
        // feed frame in two chunks
        val mid = hello.size + frame.size / 2
        dec.feed(all.copyOfRange(hello.size, mid))
        assertNull(dec.tryRead())
        dec.feed(all.copyOfRange(mid, all.size))
        val m2 = dec.tryRead()!!
        assertEquals("frame", m2.first.getString("type"))
        assertArrayEquals(byteArrayOf(1, 2, 3), m2.second)
        assertEquals(0, dec.bufferedSize())
    }

    @Test(expected = ProtocolError::class)
    fun badMagicThrows() {
        val dec = ProtocolDecoder()
        dec.feed(byteArrayOf(1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0))
        dec.tryRead()
    }
}
