package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** amendment 80 addendum_80d: gates G1 (sound), G2 (banner), G3 (speed) and the unit behaviour. */
class FieldAlarmTest {
    private data class Row(val t: Double, val level: Int, val range: Double?, val box: Double)

    /** (time, lead level, lead range, tallest central box) of the two table-top runs the plan was built on; no images, no positions. */
    private fun fixture(name: String): List<Row> =
        javaClass.classLoader!!.getResourceAsStream("field80d/$name")!!.bufferedReader().readLines().drop(1).map {
            val p = it.split(",")
            Row(p[0].toDouble(), p[1].toInt(), p[2].toDoubleOrNull(), p[3].toDouble())
        }

    private val fixtures = listOf("table_run1.csv", "table_run2.csv")
    private val mps20 = 20.0 / 3.6

    private fun danger(r: Row) = r.level >= 2 || (r.range != null && r.range <= 3.0) || r.box >= 0.5

    @Test
    fun g1EveryDangerIntervalOfTheLoggedRunsIsHeardAndRepeated() {
        for (name in fixtures) {
            val rows = fixture(name)
            val alarm = FieldAlarm()
            val beeps = rows.filter { alarm.update(it.t, it.level, it.range, it.box, mps20).beep }.map { it.t }
            var i = 0
            var intervals = 0
            while (i < rows.size) {
                if (!danger(rows[i])) { i++; continue }
                var j = i
                while (j + 1 < rows.size && danger(rows[j + 1])) j++
                val start = rows[i].t
                val end = rows[j].t
                if (end - start >= 0.3) {
                    intervals++
                    // heard: a burst starts within 0.5 s, or one of 0.7 s is still playing at the start
                    assertTrue("$name no burst at $start", beeps.any { it >= start - FieldAlarm.BURST_S && it <= start + 0.5 })
                    val during = beeps.filter { it >= start - FieldAlarm.BURST_S && it <= end }
                    val edges = during + end
                    assertTrue("$name silent gap in $start..$end", edges.zipWithNext().all { (a, b) -> b - a <= 1.5 })
                }
                i = j + 1
            }
            assertTrue("$name has danger intervals", intervals > 3)
        }
    }

    @Test
    fun g2TheBannerNeverDropsWithinASecondOfItsLastChange() {
        for (name in fixtures) {
            val tiers = AlertTiers()
            val hold = BannerHold()
            val alarm = FieldAlarm()
            var rawShown = AlertTiers.Tier.NONE
            var rawAt = -1e9
            var rawQuickDrops = 0
            var shown = AlertTiers.Tier.NONE
            var shownAt = -1e9
            var quickDrops = 0
            for (r in fixture(name)) {
                val raw = tiers.update(r.t, r.level, false, mps20).tier
                if (raw != rawShown) {
                    if (BannerHold.rank(raw) < BannerHold.rank(rawShown) && r.t - rawAt < 1.0) rawQuickDrops++
                    rawShown = raw
                    rawAt = r.t
                }
                val input = if (alarm.update(r.t, r.level, r.range, r.box, mps20).active) AlertTiers.Tier.IMMINENT else raw
                val s = hold.update(r.t, input, null).tier
                if (s != shown) {
                    if (BannerHold.rank(s) < BannerHold.rank(shown) && r.t - shownAt < 1.0) quickDrops++
                    shown = s
                    shownAt = r.t
                }
            }
            assertTrue("$name: the unheld banner does flicker ($rawQuickDrops)", rawQuickDrops > 0)
            assertEquals(name, 0, quickDrops)
        }
    }

    @Test
    fun g3APauseDoesNotMoveTheSpeedAndNoFixIsUnknown() {
        val kf = SpeedKalman(qAcc = 0.05, qBias = 0.005, rGps = 0.04)
        kf.update(0.0, 0.01)
        // the old behaviour: 180 s x 1.45 m/s2 = 261 m/s
        assertFalse(SpeedGuard.predictAllowed(180.0, 180.0))
        if (SpeedGuard.predictAllowed(180.0, 180.0)) kf.predict(1.45, 180.0)
        assertEquals(0.0, kf.speed()!!, 1e-9)
        assertTrue(SpeedGuard.predictAllowed(0.02, 0.5))
        assertFalse("no fix", SpeedGuard.predictAllowed(0.02, null))
        assertFalse("old fix", SpeedGuard.predictAllowed(0.02, 4.0))
        assertNull(SpeedGuard.liveSpeed(12.0, null))
        assertNull(SpeedGuard.liveSpeed(12.0, 6.0))
        assertNull(SpeedGuard.liveSpeed(260.0, 0.5))
        assertEquals(12.0, SpeedGuard.liveSpeed(12.0, 0.5)!!, 0.0)
    }

    @Test
    fun onlyWhileMovingAndStopsAtOnce() {
        val a = FieldAlarm()
        assertFalse("standing", a.update(0.0, 2, 1.0, 0.9, 0.0).active)
        assertFalse("unknown speed", a.update(0.1, 2, 1.0, 0.9, null).active)
        val on = a.update(0.2, 0, 2.0, 0.0, mps20)
        assertTrue(on.active && on.started && on.beep)
        assertEquals("near", on.reason)
        assertFalse(a.update(0.5, 0, 2.0, 0.0, mps20).beep)
        assertTrue("repeats", a.update(1.2, 0, 2.0, 0.0, mps20).beep)
        assertTrue("held without danger", a.update(1.9, 0, null, 0.0, mps20).active)
        val off = a.update(2.0, 0, null, 0.0, 1.0)
        assertTrue("stopping ends it at once", off.ended && !off.active)
    }

    @Test
    fun holdsOneSecondAfterDangerAndNamesTheTtcReason() {
        val a = FieldAlarm()
        assertEquals("ttc", a.update(0.0, 2, 8.0, 0.1, mps20).reason)
        assertTrue(a.update(0.9, 0, 8.0, 0.1, mps20).active)
        assertTrue(a.update(1.0, 0, 8.0, 0.1, mps20).ended)
        assertFalse("far and small", a.update(3.0, 1, 8.0, 0.1, mps20).active)
        assertTrue("a big box in the middle without a lead", a.update(4.0, 0, null, 0.55, mps20).active)
    }

    @Test
    fun bannerRisesAtOnceFallsLateAndTheNumberMovesTwiceASecond() {
        val b = BannerHold()
        assertEquals(AlertTiers.Tier.ADVISORY, b.update(0.0, AlertTiers.Tier.ADVISORY, 2.4).tier)
        val up = b.update(0.1, AlertTiers.Tier.IMMINENT, 1.4)
        assertEquals(AlertTiers.Tier.IMMINENT, up.tier)
        assertEquals(1.4, up.ttcS!!, 0.0)
        assertEquals("number kept for 0.5 s", 1.4, b.update(0.4, AlertTiers.Tier.IMMINENT, 0.9).ttcS!!, 0.0)
        assertNull("no ttc any more", b.update(0.7, AlertTiers.Tier.IMMINENT, null).ttcS)
        assertEquals(AlertTiers.Tier.IMMINENT, b.update(2.1, AlertTiers.Tier.NONE, null).tier)
        assertEquals(AlertTiers.Tier.NONE, b.update(2.2, AlertTiers.Tier.NONE, null).tier)
        val h = Hold<String>(1.0)
        assertEquals("A", h.update(0.0, "A"))
        assertEquals("A", h.update(0.5, "B"))
        assertEquals("B", h.update(1.0, "B"))
    }
}
