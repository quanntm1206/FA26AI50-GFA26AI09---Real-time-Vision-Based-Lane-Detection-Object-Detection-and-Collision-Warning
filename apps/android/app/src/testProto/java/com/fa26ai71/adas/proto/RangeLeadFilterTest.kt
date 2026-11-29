package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RangeLeadFilterTest {
    @Test
    fun rejectsTallOrHighBoxes() {
        val h = 720
        val normal = DetBox(500f, 400f, 600f, 520f, 0.9f, 2, "car")
        assertTrue(RangeLeadFilter.usableForRangeLead(normal, h))

        // height > 0.6 H
        val tall = DetBox(100f, 50f, 700f, 700f, 0.9f, 2, "car")
        assertTrue(tall.h > 0.6f * h)
        assertFalse(RangeLeadFilter.usableForRangeLead(tall, h))

        // bottom above y = 0.40 H
        val high = DetBox(500f, 40f, 620f, 200f, 0.9f, 2, "car")
        assertTrue(high.bottomY < 0.40f * h)
        assertFalse(RangeLeadFilter.usableForRangeLead(high, h))
    }

    @Test
    fun leadSelectorSkipsTracksWithoutRange() {
        val h = 720
        val excavator = DetBox(100f, 50f, 700f, 700f, 0.9f, 2, "car")
        assertFalse(RangeLeadFilter.usableForRangeLead(excavator, h))
        val tracks = listOf(
            Track(1, excavator, 0, 1, rangeM = null, rangeSigmaM = null, decorative = true),
            Track(2, DetBox(560f, 400f, 700f, 520f, 0.9f, 2, "car"), 0, 1, 25.0, 2.0),
        )
        val lead = LeadSelector.select(tracks, egoLane = null, frameW = 1280, frameH = h)
        assertEquals(2, lead?.id)
        assertNull(
            LeadSelector.select(
                listOf(tracks[0]),
                egoLane = null,
                frameW = 1280,
                frameH = h,
            ),
        )
    }
}
