package com.fa26ai71.adas.proto

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** addendum_80p: moving the SIM slider by hand in a video replay ignores the loaded GPS CSV until the next video. */
class ReplaySpeedTest {
    private val csv = GpsCsvSpeed.parse("video_ms,speed_mps,speed_acc_mps\n0,5.0,0.5\n1000,6.0,0.5\n")

    @Test
    fun gpsIsUsedUntilTheSliderOverridesIt() {
        assertSame(csv, ReplaySpeed.gps(csv, simOverride = false))
        assertNull(ReplaySpeed.gps(csv, simOverride = true))
        assertNull(ReplaySpeed.gps(null, simOverride = false))
    }

    @Test
    fun onlyAHandMoveDuringAVideoReplayOverrides() {
        assertTrue(ReplaySpeed.overrides(fromUser = true, videoReplay = true))
        assertFalse("restoring the saved value is not a hand move", ReplaySpeed.overrides(fromUser = false, videoReplay = true))
        assertFalse("camera / PC stream keep their demo speed path", ReplaySpeed.overrides(fromUser = true, videoReplay = false))
    }
}
