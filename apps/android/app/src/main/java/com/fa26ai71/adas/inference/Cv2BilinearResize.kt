package com.fa26ai71.adas.inference

import kotlin.math.floor
import kotlin.math.min

/**
 * OpenCV `INTER_LINEAR`-style bilinear resize with half-pixel centres:
 * `src = (dst + 0.5) * inv_scale - 0.5`, clamped, separable weights.
 * Produces float channels directly (no OpenCV fixed-point round-half-up).
 */
object Cv2BilinearResize {
    /**
     * Resize packed ARGB8888 [src] (row-major) to [dstW]x[dstH] RGB float planes
     * in [0,255], returned as HWC float array (size dstW*dstH*3).
     */
    fun resizeArgbToRgbFloat(
        src: IntArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
    ): FloatArray {
        require(src.size == srcW * srcH)
        require(dstW >= 1 && dstH >= 1)
        val invScaleX = srcW.toDouble() / dstW.toDouble()
        val invScaleY = srcH.toDouble() / dstH.toDouble()
        val out = FloatArray(dstW * dstH * 3)
        for (y in 0 until dstH) {
            val sy = (y + 0.5) * invScaleY - 0.5
            val syC = sy.coerceIn(0.0, (srcH - 1).toDouble())
            val y0 = floor(syC).toInt()
            val y1 = min(y0 + 1, srcH - 1)
            val fy = syC - y0
            for (x in 0 until dstW) {
                val sx = (x + 0.5) * invScaleX - 0.5
                val sxC = sx.coerceIn(0.0, (srcW - 1).toDouble())
                val x0 = floor(sxC).toInt()
                val x1 = min(x0 + 1, srcW - 1)
                val fx = sxC - x0
                val i00 = src[y0 * srcW + x0]
                val i01 = src[y0 * srcW + x1]
                val i10 = src[y1 * srcW + x0]
                val i11 = src[y1 * srcW + x1]
                val o = (y * dstW + x) * 3
                for (c in 0..2) {
                    val shift = 16 - 8 * c
                    val v00 = ((i00 shr shift) and 0xff).toDouble()
                    val v01 = ((i01 shr shift) and 0xff).toDouble()
                    val v10 = ((i10 shr shift) and 0xff).toDouble()
                    val v11 = ((i11 shr shift) and 0xff).toDouble()
                    val top = v00 * (1.0 - fx) + v01 * fx
                    val bot = v10 * (1.0 - fx) + v11 * fx
                    out[o + c] = (top * (1.0 - fy) + bot * fy).toFloat()
                }
            }
        }
        return out
    }

    /** Same as [resizeArgbToRgbFloat] but returns packed ARGB with channels rounded to nearest int. */
    fun resizeArgb(
        src: IntArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
    ): IntArray {
        val rgb = resizeArgbToRgbFloat(src, srcW, srcH, dstW, dstH)
        val out = IntArray(dstW * dstH)
        for (i in out.indices) {
            val o = i * 3
            val r = rgb[o].toInt().coerceIn(0, 255)
            val g = rgb[o + 1].toInt().coerceIn(0, 255)
            val b = rgb[o + 2].toInt().coerceIn(0, 255)
            out[i] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
        }
        return out
    }
}

enum class BenchResizeMode {
    ANDROID,
    CV2,
    ;

    companion object {
        fun fromWire(raw: String?): BenchResizeMode = when (raw?.trim()?.lowercase()) {
            null, "", "android" -> ANDROID
            "cv2" -> CV2
            else -> throw IllegalArgumentException("unknown resize mode: $raw")
        }
    }
}
