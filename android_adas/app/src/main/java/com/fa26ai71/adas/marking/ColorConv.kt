package com.fa26ai71.adas.marking

/** OpenCV 8-bit BGR2GRAY / BGR2HSV integer arithmetic (imgproc color_hsv / color_rgb), so strips match cv2 exactly. */
object ColorConv {
    private const val HSV_SHIFT = 12
    private val sdiv = IntArray(256) { if (it == 0) 0 else Math.rint((255 shl HSV_SHIFT) / it.toDouble()).toInt() }
    private val hdiv = IntArray(256) { if (it == 0) 0 else Math.rint((180 shl HSV_SHIFT) / (6.0 * it)).toInt() }

    fun gray(r: Int, g: Int, b: Int): Int = (b * 3735 + g * 19235 + r * 9798 + (1 shl 14)) shr 15   // OpenCV 4.x RGB2GRAY 8U (15-bit)

    /** -> (H 0..179, S 0..255). */
    fun hs(r: Int, g: Int, b: Int): Pair<Int, Int> {
        val v = maxOf(b, g, r); val vmin = minOf(b, g, r)
        val diff = v - vmin
        val vr = if (v == r) -1 else 0
        val vg = if (v == g) -1 else 0
        val s = (diff * sdiv[v] + (1 shl (HSV_SHIFT - 1))) shr HSV_SHIFT
        var h = (vr and (g - b)) + (vr.inv() and ((vg and (b - r + 2 * diff)) + (vg.inv() and (r - g + 4 * diff))))
        h = (h * hdiv[diff] + (1 shl (HSV_SHIFT - 1))) shr HSV_SHIFT
        if (h < 0) h += 180
        return h to s
    }

    fun isYellow(r: Int, g: Int, b: Int): Boolean { val (h, s) = hs(r, g, b); return h in 15..35 && s >= 10 }

    /** ARGB pixels (Bitmap.getPixels) -> gray plane + yellow mask. */
    fun planes(argb: IntArray): Pair<IntArray, BooleanArray> {
        val gray = IntArray(argb.size); val yel = BooleanArray(argb.size)
        for (i in argb.indices) {
            val p = argb[i]; val r = (p shr 16) and 0xff; val g = (p shr 8) and 0xff; val b = p and 0xff
            gray[i] = gray(r, g, b); yel[i] = isYellow(r, g, b)
        }
        return gray to yel
    }
}
