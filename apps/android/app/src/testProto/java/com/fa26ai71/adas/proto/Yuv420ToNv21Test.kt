package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Yuv420ToNv21Test {
    @Test
    fun planarPixelStride1NoPadding() {
        val w = 4
        val h = 4
        val y = ByteArray(w * h) { it.toByte() }
        val u = ByteArray((w / 2) * (h / 2)) { (100 + it).toByte() }
        val v = ByteArray((w / 2) * (h / 2)) { (200 + it).toByte() }
        val nv21 = Yuv420ToNv21.convert(
            w, h,
            y, w, 1,
            u, w / 2, 1,
            v, w / 2, 1,
        )
        assertEquals(w * h + w * h / 2, nv21.size)
        for (i in 0 until w * h) assertEquals(y[i], nv21[i])
        assertEquals(v[0], nv21[w * h])
        assertEquals(u[0], nv21[w * h + 1])
    }

    @Test
    fun semiPlanarPixelStride2WithRowPadding() {
        val w = 4
        val h = 4
        val yStride = 8
        val y = ByteArray(yStride * h)
        for (row in 0 until h) for (col in 0 until w) y[row * yStride + col] = (row * 10 + col).toByte()
        val chromaStride = 8
        val u = ByteArray(chromaStride * (h / 2))
        val v = ByteArray(chromaStride * (h / 2))
        for (row in 0 until h / 2) {
            for (col in 0 until w / 2) {
                u[row * chromaStride + col * 2] = (10 + row * 2 + col).toByte()
                v[row * chromaStride + col * 2] = (50 + row * 2 + col).toByte()
            }
        }
        val nv21 = Yuv420ToNv21.convert(
            w, h,
            y, yStride, 1,
            u, chromaStride, 2,
            v, chromaStride, 2,
        )
        assertEquals(24, nv21.size)
        assertEquals(0.toByte(), nv21[0])
        assertEquals(1.toByte(), nv21[1])
        assertEquals(10.toByte(), nv21[w])
        assertEquals(50.toByte(), nv21[16])
        assertEquals(10.toByte(), nv21[17])
    }

    @Test
    fun cropRectHonored() {
        val w = 8
        val h = 8
        val y = ByteArray(w * h) { 7 }
        val u = ByteArray((w / 2) * (h / 2)) { 1 }
        val v = ByteArray((w / 2) * (h / 2)) { 2 }
        val nv21 = Yuv420ToNv21.convert(
            w, h, y, w, 1, u, w / 2, 1, v, w / 2, 1,
            cropLeft = 2, cropTop = 2, cropRight = 6, cropBottom = 6,
        )
        assertEquals(4 * 4 + 4 * 4 / 2, nv21.size)
        assertTrue(nv21.all { it == 7.toByte() || it == 1.toByte() || it == 2.toByte() })
    }
}
