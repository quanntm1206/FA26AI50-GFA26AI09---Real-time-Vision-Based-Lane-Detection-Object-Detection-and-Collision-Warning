package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** prototype_v2_alerts: tiers, events and chime rate limit of [AlertTiers]; PCM shape of [PcmSynth]. */
class AlertTiersTest {
    private fun run(a: AlertTiers, seq: List<Pair<Double, Int>>, tg: Boolean = false) = seq.map { (t, l) -> a.update(t, l, tg) }

    @Test
    fun riseToImminentAndBack() {
        val o = run(AlertTiers(), listOf(0.0 to 0, 0.1 to 1, 0.2 to 2, 0.3 to 2, 0.4 to 1, 0.5 to 0))
        assertEquals(listOf("NONE", "ADVISORY", "IMMINENT", "IMMINENT", "ADVISORY", "NONE"), o.map { it.tier.name })
        assertEquals(listOf(AlertTiers.Event.ADVISORY_ON), o[1].events)
        assertTrue(o[1].chime)
        assertEquals(listOf(AlertTiers.Event.IMMINENT_ON), o[2].events)
        assertTrue(o[3].events.isEmpty())
        assertEquals(listOf(AlertTiers.Event.IMMINENT_OFF), o[4].events)     // 2 -> 1 is not a new advisory onset
        assertTrue(o[5].events.isEmpty())
    }

    @Test
    fun directJumpToImminentHasNoChime() {
        val o = run(AlertTiers(), listOf(0.0 to 0, 0.1 to 2))
        assertEquals(listOf(AlertTiers.Event.IMMINENT_ON), o[1].events)
        assertFalse(o[1].chime)
    }

    @Test
    fun chimeAtMostOncePer3s() {
        val o = run(AlertTiers(), listOf(0.0 to 1, 0.5 to 0, 1.0 to 1, 1.5 to 0, 3.0 to 1, 3.5 to 0, 6.1 to 1))
        val onsets = o.filter { AlertTiers.Event.ADVISORY_ON in it.events }
        assertEquals(4, onsets.size)                                          // every onset is an event (logged)
        assertEquals(listOf(true, false, true, true), onsets.map { it.chime }) // 0.0, (1.0 < 3 s), 3.0, 6.1
    }

    private fun runV(a: AlertTiers, seq: List<Pair<Double, Int>>, v: Double?) = seq.map { (t, l) -> a.update(t, l, false, v) }

    @Test
    fun imminentSoundNeedsHoldAndSpeed() {
        // addendum_b: a 0.3 s flicker stays silent; held 0.5 s at 30 km/h sounds once (at 0.5 s after its onset), not again in that episode
        val o = runV(AlertTiers(), listOf(0.0 to 2, 0.3 to 0, 1.0 to 2, 1.3 to 2, 1.5 to 2, 1.8 to 2, 2.5 to 2), 30 / 3.6)
        assertEquals(listOf(false, false, false, false, true, false, false), o.map { it.imminentSound })
        assertTrue(AlertTiers.Event.IMMINENT_SOUND in o[4].events)
        // below 15 km/h or unknown speed: shown, never sounded
        val slow = runV(AlertTiers(), listOf(0.0 to 2, 0.6 to 2, 1.2 to 2), 10 / 3.6)
        assertTrue(slow.none { it.imminentSound } && slow.all { it.tier == AlertTiers.Tier.IMMINENT })
        assertTrue(runV(AlertTiers(), listOf(0.0 to 2, 0.6 to 2), null).none { it.imminentSound })
    }

    @Test
    fun imminentSoundAtMostOncePer3s() {
        // two held episodes 1.5 s apart: only the first sounds; a third one >= 3 s after the first sound sounds again
        val seq = listOf(0.0 to 2, 0.5 to 2, 0.8 to 0, 1.5 to 2, 2.0 to 2, 2.2 to 0, 3.0 to 2, 3.6 to 2)
        val o = runV(AlertTiers(), seq, 40 / 3.6)
        assertEquals(listOf(false, true, false, false, false, false, false, true), o.map { it.imminentSound })
    }

    @Test
    fun tailgateOnlyWhenEnabledAndNoFcwTier() {
        val off = AlertTiers(tailgateEnabled = false).update(0.0, 0, tailgateOn = true)
        assertEquals(AlertTiers.Tier.NONE, off.tier)
        assertTrue(off.events.isEmpty())
        val a = AlertTiers(tailgateEnabled = true)
        val o1 = a.update(0.0, 0, tailgateOn = true)
        assertEquals(AlertTiers.Tier.TAILGATE, o1.tier)
        assertEquals(listOf(AlertTiers.Event.TAILGATE_ON), o1.events)
        assertEquals(AlertTiers.Tier.ADVISORY, a.update(0.1, 1, tailgateOn = true).tier)       // FCW tier wins
        assertEquals(AlertTiers.Tier.IMMINENT, a.update(0.2, 2, tailgateOn = true).tier)
        val back = a.update(0.3, 0, tailgateOn = true)
        assertEquals(AlertTiers.Tier.TAILGATE, back.tier)
        assertTrue(AlertTiers.Event.TAILGATE_ON in back.events)
    }

    @Test
    fun imminentPcmIsOneBurstOfPulses() {
        val pcm = PcmSynth.imminent()
        val rate = PcmSynth.RATE
        // addendum_b: 1 burst = 9 x 50 ms + 8 x 30 ms = 0.69 s
        assertEquals((9 * 50 + 8 * 30) / 1000.0, pcm.size.toDouble() / rate, 0.01)
        // silent gap between pulses, sound inside a pulse
        val gapMid = (50 + 15) * rate / 1000
        assertTrue((gapMid - 100 until gapMid + 100).all { pcm[it].toInt() == 0 })
        assertTrue((25 * rate / 1000 until 30 * rate / 1000).any { kotlin.math.abs(pcm[it].toInt()) > 1000 })
        val chime = PcmSynth.chime()
        assertEquals(0.24, chime.size.toDouble() / rate, 0.01)
        assertTrue(chime.maxOf { kotlin.math.abs(it.toInt()) } < pcm.maxOf { kotlin.math.abs(it.toInt()) })   // advisory quieter
    }
}
