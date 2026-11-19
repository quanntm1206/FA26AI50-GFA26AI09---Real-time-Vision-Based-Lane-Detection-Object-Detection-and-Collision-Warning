package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.random.Random

class YuvToArgbTest {
    private fun ref(yv: Int, cb: Int, cr: Int): Triple<Int, Int, Int> {
        fun c(x: Double) = x.roundToInt().coerceIn(0, 255)
        return Triple(c(yv + 1.402 * (cr - 128)), c(yv - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)), c(yv + 1.772 * (cb - 128)))
    }

    @Test
    fun matchesJfifBt601WithinOneLevel() {
        val w = 8; val h = 6
        val rnd = Random(17)
        // semi-planar chroma like MediaCodec NV12 output: pixel stride 2, interleaved U/V
        val yb = ByteArray(w * h) { rnd.nextInt(256).toByte() }
        val uv = ByteArray(w * h / 2) { rnd.nextInt(256).toByte() }
        val u = uv.copyOf()
        val v = uv.copyOfRange(1, uv.size)
        val out = IntArray(w * h)
        YuvToArgb.convert(yb, w, 1, u, w, 2, v, w, 2, 0, 0, w, h, out)
        var maxErr = 0
        for (r in 0 until h) for (c in 0 until w) {
            val yv = yb[r * w + c].toInt() and 0xff
            val cb = u[(r / 2) * w + (c / 2) * 2].toInt() and 0xff
            val cr = v[(r / 2) * w + (c / 2) * 2].toInt() and 0xff
            val (er, eg, eb) = ref(yv, cb, cr)
            val p = out[r * w + c]
            assertEquals(0xff, p ushr 24)
            maxErr = maxOf(maxErr, abs(((p shr 16) and 0xff) - er), abs(((p shr 8) and 0xff) - eg), abs((p and 0xff) - eb))
        }
        assertTrue("max channel error $maxErr", maxErr <= 1)
    }

    @Test
    fun cropOffsetAndGray() {
        // Y = 100 everywhere, neutral chroma -> gray 100; crop must not read outside
        val w = 6; val h = 4
        val yb = ByteArray(w * h) { 100 }
        val c = ByteArray(w * h / 4) { 128.toByte() }
        val out = IntArray(2 * 2)
        YuvToArgb.convert(yb, w, 1, c, w / 2, 1, c, w / 2, 1, 2, 2, 2, 2, out)
        out.forEach { assertEquals(0xff646464.toInt(), it) }
    }
}
