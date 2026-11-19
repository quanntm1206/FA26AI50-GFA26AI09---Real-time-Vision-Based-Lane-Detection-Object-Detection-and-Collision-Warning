package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 5 (S1c): TtcGate = history span >= 1 s and last range <= 60 m. Mirror: tests/phone/test_lead_debounce_replay.py. */
class TtcGateTest {
    private fun hist(spanS: Double, lastRangeM: Double, n: Int = 11, firstRangeM: Double = lastRangeM + 5.0): List<RangeSample> =
        (0 until n).map { k ->
            val f = k.toDouble() / (n - 1)
            RangeSample(1_000_000_000L + (f * spanS * 1e9).toLong(), firstRangeM + f * (lastRangeM - firstRangeM))
        }

    private fun now(h: List<RangeSample>) = h.last().tNs

    @Test
    fun constantsAreTheRegisteredValues() {
        assertEquals(1.0, TtcGate.MIN_HISTORY_S, 0.0)
        assertEquals(60.0, TtcGate.MAX_RANGE_M, 0.0)
        assertEquals(3, TtcGate.LEAD_RECENT_FRAMES)
    }

    @Test
    fun emptyAndSingleSampleHistoryFail() {
        assertFalse(TtcGate.gate(emptyList(), 0L))
        assertFalse(TtcGate.gate(listOf(RangeSample(5_000_000_000L, 20.0)), 5_000_000_000L))
    }

    @Test
    fun shortHistoryFails() {
        val h = hist(0.99, 30.0)
        assertFalse(TtcGate.gate(h, now(h)))
    }

    @Test
    fun historyOfExactlyOneSecondPasses() {
        val h = listOf(RangeSample(2_000_000_000L, 40.0), RangeSample(3_000_000_000L, 38.0))
        assertTrue(TtcGate.gate(h, 3_000_000_000L))
        assertFalse(TtcGate.gate(listOf(RangeSample(2_000_000_000L, 40.0), RangeSample(2_999_999_999L, 38.0)), 2_999_999_999L))
    }

    @Test
    fun farRangeFails() {
        val h = hist(3.0, 60.5)
        assertFalse(TtcGate.gate(h, now(h)))
        val far = hist(3.0, 100.0)
        assertFalse(TtcGate.gate(far, now(far)))
    }

    @Test
    fun rangeOfExactlySixtyMetresPasses() {
        val h = hist(2.0, 60.0)
        assertTrue(TtcGate.gate(h, now(h)))
    }

    @Test
    fun usesTheLastRangeNotTheFirst() {
        // starts at 90 m, ends at 55 m: near enough now
        val h = hist(2.0, 55.0, firstRangeM = 90.0)
        assertTrue(TtcGate.gate(h, now(h)))
        // starts at 40 m, ends at 70 m (opening): too far now
        val o = hist(2.0, 70.0, firstRangeM = 40.0)
        assertFalse(TtcGate.gate(o, now(o)))
    }

    @Test
    fun gateOpensOnceTheHistoryIsLongEnoughAndGatesTtc() {
        // a track closing from 45 m at 5 m/s, sampled at 10 Hz: no TTC for the first second, then the estimator's value
        val h = ArrayList<RangeSample>()
        var firstGated: Int? = null
        for (k in 0..20) {
            val t = 1_000_000_000L + k * 100_000_000L
            h.add(RangeSample(t, 45.0 - 0.5 * k))
            if (TtcGate.gate(h, t) && firstGated == null) firstGated = k
        }
        assertEquals(10, firstGated)
        val last = h.last().tNs
        assertNotNull(TtcEstimator.ttc(h, last))
        assertFalse(TtcGate.gate(h.take(5), h[4].tNs))
    }
}
