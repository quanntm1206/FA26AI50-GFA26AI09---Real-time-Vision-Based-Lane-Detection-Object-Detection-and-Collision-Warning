package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** app_fps_protocol_v1 amendment 4c (S1): lead debounce, hand-made candidate sequences. Mirror: tests/phone/test_lead_debounce_replay.py. */
class LeadDebounceTest {
    private val all = setOf(1, 2, 3, 4)

    /** Feeds [n] frames with the same candidate; returns the lead of each frame. */
    private fun feed(
        d: LeadDebounce, cand: Int?, n: Int, ttc: Double? = null, present: Set<Int> = all,
    ): List<Int?> = List(n) { d.update(cand, ttc, present) }

    private fun steadyOn(d: LeadDebounce, id: Int, n: Int = 10) {
        assertEquals(List<Int?>(n) { id }, feed(d, id, n))
    }

    @Test
    fun namedConstantsAreTheRegisteredValues() {
        assertEquals(5, LeadDebounce.CONFIRM_FRAMES)
        assertEquals(3, LeadDebounce.LOST_FRAMES)
        assertEquals(2.0, LeadDebounce.BYPASS_TTC_S, 0.0)
    }

    @Test
    fun steadyLeadStays() {
        val d = LeadDebounce()
        steadyOn(d, 1, 50)
        assertEquals(1, d.leadId)
    }

    @Test
    fun firstLeadIsTakenAtOnce() {
        val d = LeadDebounce()
        assertEquals(7, d.update(7, null, setOf(7)))
    }

    @Test
    fun flickerOfOneToFourFramesIsSuppressed() {
        for (k in 1..4) {
            val d = LeadDebounce()
            steadyOn(d, 1)
            assertEquals("flicker of $k frames", List<Int?>(k) { 1 }, feed(d, 2, k))
            assertEquals(List<Int?>(10) { 1 }, feed(d, 1, 10))
        }
    }

    @Test
    fun fiveConsecutiveFramesSwitch() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        assertEquals(listOf<Int?>(1, 1, 1, 1, 2), feed(d, 2, 5))
        assertEquals(listOf<Int?>(2, 2), feed(d, 2, 2))
        // and the switch holds against a short flicker back to the old track
        assertEquals(listOf<Int?>(2, 2), feed(d, 1, 2))
    }

    @Test
    fun alternatingOrInterruptedCandidatesNeverConfirm() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        val alt = (0 until 20).map { d.update(if (it % 2 == 0) 2 else 3, null, all) }
        assertEquals(List<Int?>(20) { 1 }, alt)
        // 2 2 2 2 (4 frames) then the current lead for one frame: the streak restarts
        feed(d, 2, 4)
        assertEquals(1, d.update(1, null, all))
        assertEquals(listOf<Int?>(1, 1, 1, 1, 2), feed(d, 2, 5))
    }

    @Test
    fun aNullCandidateBreaksTheStreakAndKeepsTheLead() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        feed(d, 2, 4)
        assertEquals(1, d.update(null, null, all))
        assertEquals(listOf<Int?>(1, 1, 1, 1, 2), feed(d, 2, 5))
        // a present lead is not cleared by null candidates
        assertEquals(List<Int?>(30) { 2 }, feed(d, null, 30))
    }

    @Test
    fun noLeadAndNullCandidatesGiveNull() {
        val d = LeadDebounce()
        assertEquals(List<Int?>(5) { null }, feed(d, null, 5, present = emptySet()))
        assertNull(d.leadId)
    }

    @Test
    fun missingLeadSwitchesAfterThreeFrames() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        val without1 = setOf(2, 3, 4)
        assertEquals(listOf<Int?>(1, 1, 2, 2), feed(d, 2, 4, present = without1))
    }

    @Test
    fun missingLeadWithoutCandidateEndsTheLead() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        assertEquals(listOf<Int?>(1, 1, null, null), feed(d, null, 4, present = setOf(2, 3)))
        // then the next candidate is taken at once
        assertEquals(3, d.update(3, null, all))
    }

    @Test
    fun aShorterAbsenceResets() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        val without1 = setOf(2, 3)
        assertEquals(listOf<Int?>(1, 1), feed(d, null, 2, present = without1))
        // track 1 is back: the absence counter restarts, so two more absent frames do not end the lead (2 + 2 >= 3 in a row would)
        assertEquals(listOf<Int?>(1), feed(d, null, 1))
        assertEquals(listOf<Int?>(1, 1), feed(d, null, 2, present = without1))
        assertEquals(1, d.leadId)
    }

    @Test
    fun lowTtcCandidateSwitchesAtOnce() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        assertEquals(2, d.update(2, 1.99, all))
        assertEquals(2, d.leadId)
    }

    @Test
    fun ttcAtTheThresholdOrUnknownDoesNotBypass() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        assertEquals(1, d.update(2, 2.0, all))
        assertEquals(1, d.update(3, null, all))
        assertEquals(1, d.update(4, Double.NaN, all))
        assertEquals(1, d.update(2, 7.5, all))
    }

    @Test
    fun ttcOfTheCurrentLeadIsNotABypass() {
        val d = LeadDebounce()
        steadyOn(d, 1)
        assertEquals(List<Int?>(5) { 1 }, feed(d, 1, 5, ttc = 0.5))
    }

    @Test
    fun s1bBypassAt27SwitchesAWarningCandidateAtOnce() {
        val s1 = LeadDebounce()
        val s1b = LeadDebounce(bypassTtcS = LeadDebounce.BYPASS_TTC_S1B)
        steadyOn(s1, 1); steadyOn(s1b, 1)
        assertEquals(1, s1.update(2, 2.37, all))    // S1: 2.37 >= 2.0, waits
        assertEquals(2, s1b.update(2, 2.37, all))   // S1b: 2.37 < 2.7, at once
    }

    @Test
    fun customParametersAndReset() {
        val d = LeadDebounce(confirmFrames = 2, lostFrames = 1, bypassTtcS = 1.0)
        steadyOn(d, 1, 3)
        assertEquals(listOf<Int?>(1, 2), feed(d, 2, 2))
        assertEquals(2, d.update(1, 1.5, all))   // 1.5 >= 1.0: no bypass, 1 has one frame of two
        d.reset()
        assertNull(d.leadId)
        assertEquals(3, d.update(3, null, all))
    }

    @Test(expected = IllegalArgumentException::class)
    fun confirmFramesMustBePositive() { LeadDebounce(confirmFrames = 0) }

    @Test(expected = IllegalArgumentException::class)
    fun lostFramesMustBePositive() { LeadDebounce(lostFrames = 0) }
}
