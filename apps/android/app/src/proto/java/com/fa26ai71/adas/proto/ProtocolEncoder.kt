package com.fa26ai71.adas.proto

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

object ProtocolEncoder {
    val MAGIC: ByteArray = byteArrayOf(
        'A'.code.toByte(),
        'D'.code.toByte(),
        'A'.code.toByte(),
        'S'.code.toByte(),
    )
    const val HEADER_LEN_MAX = 1 shl 20
    const val PAYLOAD_LEN_MAX = 16 shl 20

    fun encode(header: JSONObject, payload: ByteArray = ByteArray(0)): ByteArray {
        val raw = header.toString().toByteArray(StandardCharsets.UTF_8)
        val out = ByteArray(4 + 8 + raw.size + payload.size)
        System.arraycopy(MAGIC, 0, out, 0, 4)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.BIG_ENDIAN)
        buf.position(4)
        buf.putInt(raw.size)
        buf.putInt(payload.size)
        System.arraycopy(raw, 0, out, 12, raw.size)
        System.arraycopy(payload, 0, out, 12 + raw.size, payload.size)
        return out
    }

    fun decode(message: ByteArray): Pair<JSONObject, ByteArray> {
        require(message.size >= 12) { "truncated framing" }
        require(
            message[0] == MAGIC[0] &&
                message[1] == MAGIC[1] &&
                message[2] == MAGIC[2] &&
                message[3] == MAGIC[3],
        ) { "bad magic" }
        val buf = ByteBuffer.wrap(message).order(ByteOrder.BIG_ENDIAN)
        buf.position(4)
        val headerLen = buf.int
        val payloadLen = buf.int
        require(headerLen in 0..HEADER_LEN_MAX) { "header_len $headerLen" }
        require(payloadLen in 0..PAYLOAD_LEN_MAX) { "payload_len $payloadLen" }
        require(message.size == 12 + headerLen + payloadLen) { "length mismatch" }
        val headerRaw = message.copyOfRange(12, 12 + headerLen)
        val payload = message.copyOfRange(12 + headerLen, message.size)
        val header = JSONObject(String(headerRaw, StandardCharsets.UTF_8))
        return header to payload
    }
}
