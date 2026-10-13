package com.fa26ai71.adas.proto

import android.graphics.Rect

/**
 * Stride-aware YUV_420_888 → NV21 conversion.
 * Handles pixelStride 1 (planar) and 2 (semi-planar / interleaved UV), and rowStride ≥ width.
 */
object Yuv420ToNv21 {
    fun convert(
        width: Int,
        height: Int,
        y: ByteArray,
        yRowStride: Int,
        yPixelStride: Int,
        u: ByteArray,
        uRowStride: Int,
        uPixelStride: Int,
        v: ByteArray,
        vRowStride: Int,
        vPixelStride: Int,
        crop: Rect = Rect(0, 0, width, height),
    ): ByteArray {
        require(width > 0 && height > 0)
        val left = crop.left.coerceIn(0, width - 1)
        val top = crop.top.coerceIn(0, height - 1)
        val right = crop.right.coerceIn(left + 1, width)
        val bottom = crop.bottom.coerceIn(top + 1, height)
        val outW = right - left
        val outH = bottom - top
        val nv21 = ByteArray(outW * outH + outW * outH / 2)

        var out = 0
        for (row in top until bottom) {
            val yRow = row * yRowStride
            if (yPixelStride == 1) {
                val src = yRow + left
                System.arraycopy(y, src, nv21, out, outW)
                out += outW
            } else {
                var col = left
                while (col < right) {
                    nv21[out++] = y[yRow + col * yPixelStride]
                    col++
                }
            }
        }

        val chromaTop = top / 2
        val chromaBottom = (bottom + 1) / 2
        val chromaLeft = left / 2
        val chromaRight = (right + 1) / 2
        val chromaOutW = outW / 2
        for (row in chromaTop until chromaBottom) {
            val uRow = row * uRowStride
            val vRow = row * vRowStride
            var col = chromaLeft
            var written = 0
            while (col < chromaRight && written < chromaOutW) {
                nv21[out++] = v[vRow + col * vPixelStride]
                nv21[out++] = u[uRow + col * uPixelStride]
                col++
                written++
            }
            // Pad odd widths if crop produced fewer chroma samples than expected.
            while (written < chromaOutW) {
                nv21[out++] = 0
                nv21[out++] = 0
                written++
            }
        }
        return nv21
    }
}
