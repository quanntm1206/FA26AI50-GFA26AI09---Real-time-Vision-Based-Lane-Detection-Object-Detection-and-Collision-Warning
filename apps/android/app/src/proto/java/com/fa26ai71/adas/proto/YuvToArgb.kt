package com.fa26ai71.adas.proto

/**
 * YUV_420_888 planes -> ARGB_8888 without the old NV21 -> JPEG q90 -> decode round trip (phone_lane_release_protocol_v1, A4).
 * Same colour semantics as that path: YuvImage.compressToJpeg stores the samples as JFIF (full-range BT.601) and
 * BitmapFactory decodes them back with the same matrix, so here R = Y + 1.402 (V-128), G = Y - 0.344136 (U-128)
 * - 0.714136 (V-128), B = Y + 1.772 (U-128), 2x2 chroma (no JPEG quantisation / chroma upsampling).
 * Chroma terms come from 256-entry tables (fixed point 16.16, rounded) and the clamp from a padded table; one chroma
 * sample is read per 2x2 block.
 */
object YuvToArgb {
    private val crR = IntArray(256) { ((1.402 * (it - 128)) * 65536).toInt() }
    private val cbG = IntArray(256) { ((0.344136 * (it - 128)) * 65536).toInt() }
    private val crG = IntArray(256) { ((0.714136 * (it - 128)) * 65536).toInt() }
    private val cbB = IntArray(256) { ((1.772 * (it - 128)) * 65536).toInt() }
    // index = value + CLAMP_OFF, value range -227..482 (Y 0..255 plus the largest chroma terms)
    private const val CLAMP_OFF = 256
    private val clamp = IntArray(1024) { (it - CLAMP_OFF).coerceIn(0, 255) }

    fun convert(
        y: ByteArray, yRowStride: Int, yPixelStride: Int,
        u: ByteArray, uRowStride: Int, uPixelStride: Int,
        v: ByteArray, vRowStride: Int, vPixelStride: Int,
        cropLeft: Int, cropTop: Int, width: Int, height: Int,
        out: IntArray,
    ) {
        require(out.size >= width * height) { "out ${out.size} < ${width * height}" }
        val cl = clamp
        for (row in 0 until height) {
            val yy = row + cropTop
            val yBase = yy * yRowStride
            val cRow = yy shr 1
            val uBase = cRow * uRowStride
            val vBase = cRow * vRowStride
            var o = row * width
            var col = 0
            while (col < width) {
                val xx = col + cropLeft
                val cx = xx shr 1
                val cb = u[uBase + cx * uPixelStride].toInt() and 0xff
                val cr = v[vBase + cx * vPixelStride].toInt() and 0xff
                val dr = crR[cr] + 32768
                val dg = 32768 - cbG[cb] - crG[cr]
                val db = cbB[cb] + 32768
                // pixels xx and (xx | 1) share this chroma sample
                val end = minOf(width, col + (if (xx and 1 == 0) 2 else 1))
                while (col < end) {
                    val yf = (y[yBase + (col + cropLeft) * yPixelStride].toInt() and 0xff) shl 16
                    out[o++] = -0x1000000 or
                        (cl[((yf + dr) shr 16) + CLAMP_OFF] shl 16) or
                        (cl[((yf + dg) shr 16) + CLAMP_OFF] shl 8) or
                        cl[((yf + db) shr 16) + CLAMP_OFF]
                    col++
                }
            }
        }
    }
}
