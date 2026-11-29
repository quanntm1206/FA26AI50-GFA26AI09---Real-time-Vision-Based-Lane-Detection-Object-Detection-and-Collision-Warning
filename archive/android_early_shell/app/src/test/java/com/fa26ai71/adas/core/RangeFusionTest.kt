package com.fa26ai71.adas.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RangeFusionTest {
    @Test
    fun `inverse variance fusion favors the precise cue`() {
        val estimate = RangeFusion.fuse(
            trackId = "t1",
            cues = listOf(
                RangeCue("size", 10.0, 1.0, timestampNs = 1_000_000_000L),
                RangeCue("ground_plane", 14.0, 2.0, timestampNs = 1_000_000_000L),
            ),
            timestampNs = 1_000_000_000L,
        )

        assertEquals(10.8, estimate.rangeLongitudinalM ?: 0.0, 1e-9)
        assertEquals(kotlin.math.sqrt(1.0 / 1.25), estimate.rangeSigmaM ?: 0.0, 1e-9)
    }

    @Test
    fun `three sigma disagreement abstains`() {
        val estimate = RangeFusion.fuse(
            trackId = "t1",
            cues = listOf(
                RangeCue("size", 10.0, 0.5, timestampNs = 1_000_000_000L),
                RangeCue("ground_plane", 20.0, 0.5, timestampNs = 1_000_000_000L),
            ),
            timestampNs = 1_000_000_000L,
        )

        assertNull(estimate.rangeLongitudinalM)
        assertTrue("CUE_DISAGREEMENT_3SIGMA" in estimate.reasonCodes)
    }

    @Test
    fun `stale cue is not reused indefinitely`() {
        val estimate = RangeFusion.fuse(
            trackId = "t1",
            cues = listOf(RangeCue("size", 12.0, 1.0, timestampNs = 0L)),
            timestampNs = 1_000_000_000L,
            maxAgeNs = 300_000_000L,
        )

        assertNull(estimate.rangeLongitudinalM)
        assertTrue(estimate.stale)
        assertTrue("STALE_CUE_IGNORED" in estimate.reasonCodes)
    }
}
