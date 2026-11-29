package com.fa26ai71.adas.proto

import com.fa26ai71.adas.inference.Cv2BilinearResize
import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.floor
import kotlin.math.min

class Cv2BilinearResizeTest {
    private fun sample(
        src: IntArray,
        srcW: Int,
        srcH: Int,
        dstX: Int,
        dstY: Int,
        dstW: Int,
        dstH: Int,
        channel: Int,
    ): Float {
        val invScaleX = srcW.toDouble() / dstW
        val invScaleY = srcH.toDouble() / dstH
        val sy = (dstY + 0.5) * invScaleY - 0.5
        val sx = (dstX + 0.5) * invScaleX - 0.5
        val syC = sy.coerceIn(0.0, (srcH - 1).toDouble())
        val sxC = sx.coerceIn(0.0, (srcW - 1).toDouble())
        val y0 = floor(syC).toInt()
        val y1 = min(y0 + 1, srcH - 1)
        val x0 = floor(sxC).toInt()
        val x1 = min(x0 + 1, srcW - 1)
        val fy = syC - y0
        val fx = sxC - x0
        val shift = 16 - 8 * channel
        fun ch(p: Int) = ((p shr shift) and 0xff).toDouble()
        val v00 = ch(src[y0 * srcW + x0])
        val v01 = ch(src[y0 * srcW + x1])
        val v10 = ch(src[y1 * srcW + x0])
        val v11 = ch(src[y1 * srcW + x1])
        return ((v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy).toFloat()
    }

    @Test
    fun fourByFourToTwoByTwo() {
        val srcW = 4
        val srcH = 4
        val src = IntArray(srcW * srcH) { i ->
            val x = i % srcW
            val y = i / srcW
            (0xff shl 24) or ((x * 40) shl 16) or ((y * 50) shl 8) or (x * y * 10)
        }
        val out = Cv2BilinearResize.resizeArgbToRgbFloat(src, srcW, srcH, 2, 2)
        for (y in 0 until 2) {
            for (x in 0 until 2) {
                val o = (y * 2 + x) * 3
                assertEquals(sample(src, srcW, srcH, x, y, 2, 2, 0), out[o], 1e-4f)
                assertEquals(sample(src, srcW, srcH, x, y, 2, 2, 1), out[o + 1], 1e-4f)
                assertEquals(sample(src, srcW, srcH, x, y, 2, 2, 2), out[o + 2], 1e-4f)
            }
        }
    }

    @Test
    fun threeByFiveToSevenByFour() {
        val srcW = 3
        val srcH = 5
        val src = IntArray(srcW * srcH) { i ->
            val v = (i * 17) % 256
            (0xff shl 24) or (v shl 16) or (((v + 40) % 256) shl 8) or ((v + 80) % 256)
        }
        val dstW = 7
        val dstH = 4
        val out = Cv2BilinearResize.resizeArgbToRgbFloat(src, srcW, srcH, dstW, dstH)
        for (y in 0 until dstH) {
            for (x in 0 until dstW) {
                val o = (y * dstW + x) * 3
                assertEquals(sample(src, srcW, srcH, x, y, dstW, dstH, 0), out[o], 1e-4f)
                assertEquals(sample(src, srcW, srcH, x, y, dstW, dstH, 1), out[o + 1], 1e-4f)
                assertEquals(sample(src, srcW, srcH, x, y, dstW, dstH, 2), out[o + 2], 1e-4f)
            }
        }
    }
}
