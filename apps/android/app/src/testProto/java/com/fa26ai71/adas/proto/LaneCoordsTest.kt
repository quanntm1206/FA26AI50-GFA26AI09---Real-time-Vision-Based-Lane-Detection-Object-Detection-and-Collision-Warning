package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class LaneCoordsTest {
    @Test
    fun cropTopAndScaleMapToFrame() {
        val cropTop = 122
        val cropH = 590
        val cropW = 1280
        val (x, y) = LaneCoords.cropModelToFrame(
            mx = 400f,
            my = 320f,
            cropLeft = 0,
            cropTop = cropTop,
            cropW = cropW,
            cropH = cropH,
            modelW = 800,
            modelH = 320,
        )
        assertEquals(640f, x, 1e-3f)
        assertEquals(cropTop + cropH.toFloat(), y, 1e-3f)

        val mapped = LaneCoords.mapLaneCropModelToFrame(
            listOf(0f to 0f, 800f to 160f),
            cropLeft = 10,
            cropTop = cropTop,
            cropW = cropW,
            cropH = cropH,
            modelW = 800,
            modelH = 320,
        )
        assertEquals(10f, mapped[0].first, 1e-3f)
        assertEquals(cropTop.toFloat(), mapped[0].second, 1e-3f)
        assertEquals(10f + cropW.toFloat(), mapped[1].first, 1e-3f)
        assertEquals(cropTop + cropH / 2f, mapped[1].second, 1e-3f)
    }

    @Test
    fun fitCenterLetterboxes() {
        val (x, y) = LaneCoords.fitCenter(0f, 0f, 960, 540, 2400, 1080)
        assertEquals(240f, x, 1e-3f)
        assertEquals(0f, y, 1e-3f)
        val (x2, y2) = LaneCoords.fitCenter(960f, 540f, 960, 540, 2400, 1080)
        assertEquals(240f + 1920f, x2, 1e-3f)
        assertEquals(1080f, y2, 1e-3f)
    }
}
