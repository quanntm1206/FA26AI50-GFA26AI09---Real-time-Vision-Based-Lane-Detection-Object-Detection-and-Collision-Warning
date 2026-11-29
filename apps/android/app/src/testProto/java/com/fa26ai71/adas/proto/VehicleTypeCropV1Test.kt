package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.round

class VehicleTypeCropV1Test {
    @Test
    fun marginCropGeometryAndTruncation() {
        // mx=0.08*100=8, my=0.08*50=4 → floor(max(0,10-8))=2 … floor(min(200,110+8))=118
        val box = VehicleTypeCropV1.marginCrop(200, 100, 10.0, 20.0, 110.0, 70.0)
        assertNotNull(box)
        assertEquals(2, box!!.x0)
        assertEquals(16, box.y0)
        assertEquals(118, box.x1)
        assertEquals(74, box.y1)
    }

    @Test
    fun rejectsTinyOrEmptyCrop() {
        assertNull(VehicleTypeCropV1.marginCrop(50, 50, 0.0, 0.0, 5.0, 5.0))
        assertNull(VehicleTypeCropV1.marginCrop(10, 10, 20.0, 20.0, 25.0, 25.0))
    }

    @Test
    fun shortestSideResizeAndCentreCrop() {
        // 40x20 → shortest=20, s=224/20=11.2 → round(40*11.2)=448, round(20*11.2)=224
        val srcW = 40
        val srcH = 20
        val src = IntArray(srcW * srcH) { i ->
            val x = i % srcW
            val y = i / srcW
            (0xff shl 24) or ((x and 0xff) shl 16) or ((y and 0xff) shl 8) or 128
        }
        val (resized, rw, rh) = VehicleTypeCropV1.resizeShortestSideRgb(src, srcW, srcH, 224)
        assertEquals(448, rw)
        assertEquals(224, rh)
        assertEquals(rw * rh * 3, resized.size)
        val centred = VehicleTypeCropV1.centreCropRgb(resized, rw, rh, 224)
        assertEquals(224 * 224 * 3, centred.size)
        val nchw = VehicleTypeCropV1.toNchw01(centred, 224)
        assertEquals(3 * 224 * 224, nchw.size)
        assertTrue(nchw.all { it in 0f..1f })
    }

    @Test
    fun roundMatchesPythonForScale() {
        val s = 224.0 / 20.0
        assertEquals(448, round(40 * s).toInt())
        assertEquals(224, round(20 * s).toInt())
    }
}
