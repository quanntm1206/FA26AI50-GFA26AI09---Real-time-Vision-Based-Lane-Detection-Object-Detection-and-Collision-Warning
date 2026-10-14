package com.fa26ai71.adas.proto

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/**
 * Phone vehicle-type preprocess **crop_v1** (protocol phone_vehicle_type v1 / method_fixed).
 *
 * Must stay bit-for-bit with the Python replica:
 * 1. Margin crop: `mx = 0.08*(x2-x1)`, `my = 0.08*(y2-y1)`;
 *    rows `floor(max(0,y1-my)) until floor(min(h,y2+my))`, cols same with x
 *    (Python `int()` truncation of non-negative floats). Reject if empty or min side &lt; 8.
 * 2. Resize so the **shortest** side = [imgsz] (default 224) keeping aspect:
 *    `s = imgsz/min(w,h)`, `new = (round(w*s), round(h*s))`, bilinear with half-pixel centres
 *    `src = (dst+0.5)/scale - 0.5` clamped to `[0, size-1]`, no antialias.
 * 3. Centre crop [imgsz]x[imgsz] with offset `floor((W-imgsz)/2)`.
 * 4. RGB, /255, NCHW float32.
 */
object VehicleTypeCropV1 {
    data class CropBox(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
        val width: Int get() = x1 - x0
        val height: Int get() = y1 - y0
    }

    /** Margin crop geometry; null if rejected. */
    fun marginCrop(
        imgW: Int,
        imgH: Int,
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
        marginFrac: Double = 0.08,
        minSide: Int = 8,
    ): CropBox? {
        val mx = (x2 - x1) * marginFrac
        val my = (y2 - y1) * marginFrac
        // Python int() on non-negative floats truncates toward zero (= floor for >=0).
        val c0 = floor(max(0.0, x1 - mx)).toInt()
        val c1 = floor(min(imgW.toDouble(), x2 + mx)).toInt()
        val r0 = floor(max(0.0, y1 - my)).toInt()
        val r1 = floor(min(imgH.toDouble(), y2 + my)).toInt()
        if (c1 <= c0 || r1 <= r0) return null
        if (min(c1 - c0, r1 - r0) < minSide) return null
        return CropBox(c0, r0, c1, r1)
    }

    /**
     * Bilinear resize of a single-channel (or packed) plane using half-pixel centres.
     * [src] is row-major HWC RGB uint8 as separate planes via [get] (r,g,b each 0..255).
     */
    fun resizeShortestSideRgb(
        srcRgb: IntArray,
        srcW: Int,
        srcH: Int,
        imgsz: Int = 224,
    ): Triple<FloatArray, Int, Int> {
        require(srcRgb.size == srcW * srcH)
        val s = imgsz.toDouble() / min(srcW, srcH).toDouble()
        val dstW = round(srcW * s).toInt().coerceAtLeast(1)
        val dstH = round(srcH * s).toInt().coerceAtLeast(1)
        val scaleX = dstW.toDouble() / srcW.toDouble()
        val scaleY = dstH.toDouble() / srcH.toDouble()
        val out = FloatArray(dstW * dstH * 3)
        for (y in 0 until dstH) {
            val sy = ((y + 0.5) / scaleY) - 0.5
            val syClamped = sy.coerceIn(0.0, (srcH - 1).toDouble())
            val y0 = floor(syClamped).toInt()
            val y1 = min(y0 + 1, srcH - 1)
            val fy = syClamped - y0
            for (x in 0 until dstW) {
                val sx = ((x + 0.5) / scaleX) - 0.5
                val sxClamped = sx.coerceIn(0.0, (srcW - 1).toDouble())
                val x0 = floor(sxClamped).toInt()
                val x1 = min(x0 + 1, srcW - 1)
                val fx = sxClamped - x0
                val i00 = srcRgb[y0 * srcW + x0]
                val i01 = srcRgb[y0 * srcW + x1]
                val i10 = srcRgb[y1 * srcW + x0]
                val i11 = srcRgb[y1 * srcW + x1]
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
        return Triple(out, dstW, dstH)
    }

    fun centreCropRgb(
        rgb: FloatArray,
        w: Int,
        h: Int,
        imgsz: Int = 224,
    ): FloatArray {
        require(rgb.size == w * h * 3)
        require(w >= imgsz && h >= imgsz)
        val ox = floor((w - imgsz) / 2.0).toInt()
        val oy = floor((h - imgsz) / 2.0).toInt()
        val out = FloatArray(imgsz * imgsz * 3)
        for (y in 0 until imgsz) {
            for (x in 0 until imgsz) {
                val si = ((oy + y) * w + (ox + x)) * 3
                val di = (y * imgsz + x) * 3
                out[di] = rgb[si]
                out[di + 1] = rgb[si + 1]
                out[di + 2] = rgb[si + 2]
            }
        }
        return out
    }

    /** HWC float RGB 0..255 → NCHW float32 /255. */
    fun toNchw01(hwcRgb: FloatArray, side: Int): FloatArray {
        require(hwcRgb.size == side * side * 3)
        val plane = side * side
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            out[0 * plane + i] = hwcRgb[i * 3] / 255f
            out[1 * plane + i] = hwcRgb[i * 3 + 1] / 255f
            out[2 * plane + i] = hwcRgb[i * 3 + 2] / 255f
        }
        return out
    }

    /**
     * Full crop_v1 from a packed ARGB [srcArgb] image.
     * @return NCHW float32 or null if crop rejected.
     */
    fun preprocessArgb(
        srcArgb: IntArray,
        imgW: Int,
        imgH: Int,
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
        imgsz: Int = 224,
    ): FloatArray? {
        val box = marginCrop(imgW, imgH, x1, y1, x2, y2) ?: return null
        val crop = IntArray(box.width * box.height)
        for (y in 0 until box.height) {
            val sy = box.y0 + y
            System.arraycopy(srcArgb, sy * imgW + box.x0, crop, y * box.width, box.width)
        }
        val (resized, rw, rh) = resizeShortestSideRgb(crop, box.width, box.height, imgsz)
        val centred = centreCropRgb(resized, rw, rh, imgsz)
        return toNchw01(centred, imgsz)
    }
}
