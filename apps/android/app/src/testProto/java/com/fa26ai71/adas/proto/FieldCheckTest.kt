package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FieldCheckTest {
    private val good = FieldCheck.Input(
        batteryPct = 90, charging = true, batteryTempC = 30f, freeBytes = 5_000_000_000L, mediaVolume = 12, mediaVolumeMax = 15,
        ringerNormal = true, doNotDisturb = true, gpsEnabled = true, recordVideo = true, rightPathOn = true, calibrated = true,
        fy = 1000.0, bumperM = 1.2, cameraHeightM = 1.5,
    )

    @Test
    fun theFocalLineSaysWhereTheNumberComesFrom() {
        assertTrue(FieldCheck.lines(good.copy(fy = null, autoFy = 852.2)).last().text.contains("theo thông số máy 852"))
        assertEquals(1, bad(good.copy(fy = null, autoFy = null)).size)
    }

    private fun bad(i: FieldCheck.Input) = FieldCheck.lines(i).filter { !it.ok }.map { it.text }

    @Test
    fun aReadyPhoneHasNoWarning() {
        assertEquals(emptyList<String>(), bad(good))
        assertTrue(FieldCheck.lines(good).last().text.contains("nhập tay 1000"))
    }

    @Test
    fun eachProblemIsFlagged() {
        assertEquals(1, bad(good.copy(batteryPct = 20, charging = false)).size)
        assertEquals("charging is enough", 0, bad(good.copy(batteryPct = 20)).size)
        assertEquals(1, bad(good.copy(freeBytes = 1_500_000_000L)).size)
        assertEquals(1, bad(good.copy(mediaVolume = 1)).size)
        assertEquals(2, bad(good.copy(ringerNormal = false, doNotDisturb = false)).size)
        assertEquals(1, bad(good.copy(gpsEnabled = false)).size)
        assertEquals(1, bad(good.copy(calibrated = false)).size)
        assertEquals("no right path, no calibration needed", 0, bad(good.copy(calibrated = false, rightPathOn = false)).size)
        assertEquals(1, bad(good.copy(recordVideo = false)).size)
        assertEquals(1, bad(good.copy(batteryTempC = 41f)).size)
    }

    @Test
    fun statusLineShowsRecordingGpsSpaceAndHeat() {
        assertEquals("REC 03:05 | GPS ok | 4.1 GB | 31°C", FieldCheck.status(185, 1.0, 4_100_000_000L, 31f))
        assertEquals("KHÔNG QUAY | GPS MẤT | 0.8 GB | 41°C NÓNG", FieldCheck.status(null, null, 800_000_000L, 41f))
        assertFalse(FieldCheck.statusAlert(true, 10, 1.0, 4_000_000_000L, 30f))
        assertTrue(FieldCheck.statusAlert(true, null, 1.0, 4_000_000_000L, 30f))
        assertFalse("video off on purpose", FieldCheck.statusAlert(false, null, 1.0, 4_000_000_000L, 30f))
        assertTrue(FieldCheck.statusAlert(true, 10, 9.0, 4_000_000_000L, 30f))
    }

    @Test
    fun segmentNames() {
        assertEquals("video.mp4", FieldCheck.videoFileName(1))
        assertEquals("video_02.mp4", FieldCheck.videoFileName(2))
        assertEquals(0.0, FieldCheck.videoHours(100L), 0.0)
    }
}
