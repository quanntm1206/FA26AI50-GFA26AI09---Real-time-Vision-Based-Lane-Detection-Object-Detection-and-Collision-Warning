package com.fa26ai71.adas.proto

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

class ProtocolError(message: String) : Exception(message)

/**
 * Buffered ADAS message reader (handles partial TCP reads).
 * Wire format matches `src/adas_baselines/app/protocol.py`.
 */
class ProtocolDecoder {
    private val buf = ByteArrayOutputBuffer()

    fun feed(chunk: ByteArray, offset: Int = 0, length: Int = chunk.size) {
        buf.write(chunk, offset, length)
    }

    fun feed(chunk: ByteArray) = feed(chunk, 0, chunk.size)

    /** Returns the next complete message, or null if more bytes are needed. */
    fun tryRead(): Pair<JSONObject, ByteArray>? {
        if (buf.size < 4) return null
        val magic = buf.peek(0, 4)
        if (magic[0] != ProtocolEncoder.MAGIC[0] ||
            magic[1] != ProtocolEncoder.MAGIC[1] ||
            magic[2] != ProtocolEncoder.MAGIC[2] ||
            magic[3] != ProtocolEncoder.MAGIC[3]
        ) {
            throw ProtocolError("bad magic")
        }
        if (buf.size < 12) return null
        val lens = buf.peek(4, 8)
        val bb = ByteBuffer.wrap(lens).order(ByteOrder.BIG_ENDIAN)
        val headerLen = bb.int
        val payloadLen = bb.int
        if (headerLen !in 0..ProtocolEncoder.HEADER_LEN_MAX) {
            throw ProtocolError("header_len $headerLen")
        }
        if (payloadLen !in 0..ProtocolEncoder.PAYLOAD_LEN_MAX) {
            throw ProtocolError("payload_len $payloadLen")
        }
        val total = 12 + headerLen + payloadLen
        if (buf.size < total) return null
        val message = buf.consume(total)
        val headerRaw = message.copyOfRange(12, 12 + headerLen)
        val payload = message.copyOfRange(12 + headerLen, message.size)
        val header = JSONObject(String(headerRaw, StandardCharsets.UTF_8))
        return header to payload
    }

    fun bufferedSize(): Int = buf.size

    private class ByteArrayOutputBuffer {
        private var data = ByteArray(0)
        var size: Int = 0
            private set

        fun write(chunk: ByteArray, offset: Int, length: Int) {
            ensure(size + length)
            System.arraycopy(chunk, offset, data, size, length)
            size += length
        }

        fun peek(offset: Int, length: Int): ByteArray = data.copyOfRange(offset, offset + length)

        fun consume(length: Int): ByteArray {
            val out = data.copyOfRange(0, length)
            val remain = size - length
            if (remain > 0) {
                System.arraycopy(data, length, data, 0, remain)
            }
            size = remain
            return out
        }

        private fun ensure(need: Int) {
            if (need <= data.size) return
            var cap = if (data.isEmpty()) 4096 else data.size
            while (cap < need) cap *= 2
            data = data.copyOf(cap)
        }
    }
}
