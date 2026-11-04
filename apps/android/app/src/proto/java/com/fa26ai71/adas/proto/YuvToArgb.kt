package com.fa26ai71.adas.proto

/**
 * YUV_420_888 planes -> ARGB_8888 without the old NV21 -> JPEG q90 -> decode round trip (phone_lane_release_protocol_v1, A4).
 * Same colour semantics as that path: YuvImage.compressToJpeg stores the samples as JFIF (full-range BT.601) and
 * BitmapFactory decodes them back with the same matrix, so here R = Y + 1.402 (V-128), G = Y - 0.344136 (U-128)
 * - 0.714136 (V-128), B = Y + 1.772 (U-128), fixed point 16.16, 2x2 chroma (no JPEG quantisation / chroma upsampling).
 */
object YuvToArgb {
    private const val CR_R = 91881   // 1.402 * 65536
    private const val CB_G = 22554   // 0.344136 * 65536
    private const val CR_G = 46802   // 0.714136 * 65536
    private const val CB_B = 116130  // 1.772 * 65536

    fun convert(
        y: ByteArray, yRowStride: Int, yPixelStride: Int,
        u: ByteArray, uRowStride: Int, uPixelStride: Int,
        v: ByteArray, vRowStride: Int, vPixelStride: Int,
        cropLeft: Int, cropTop: Int, width: Int, height: Int,
        out: IntArray,
    ) {
        require(out.size >= width * height) { "out ${out.size} < ${width * height}" }
        var o = 0
        for (row in 0 until height) {
            val yy = row + cropTop
            val yBase = yy * yRowStride
            val cRow = yy shr 1
            val uBase = cRow * uRowStride
            val vBase = cRow * vRowStride
            for (col in 0 until width) {
                val xx = col + cropLeft
                val yv = y[yBase + xx * yPixelStride].toInt() and 0xff
                val cx = xx shr 1
                val cb = (u[uBase + cx * uPixelStride].toInt() and 0xff) - 128
                val cr = (v[vBase + cx * vPixelStride].toInt() and 0xff) - 128
                val yf = yv shl 16
                val r = clamp((yf + CR_R * cr + 32768) shr 16)
                val g = clamp((yf - CB_G * cb - CR_G * cr + 32768) shr 16)
                val b = clamp((yf + CB_B * cb + 32768) shr 16)
                out[o++] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
    }

    private fun clamp(c: Int): Int = if (c < 0) 0 else if (c > 255) 255 else c
}
