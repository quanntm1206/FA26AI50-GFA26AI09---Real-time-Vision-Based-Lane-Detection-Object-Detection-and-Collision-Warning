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

    private fun danger(r: Row) = r.level >= 2 || (if (r.range != null) r.range <= 3.0 else r.box >= 0.5)
    /** 2 s at 20 km/h. */
    private val need20 = 2.0 * 20.0 / 3.6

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
            val gap = GapWarning()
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
                val on = alarm.update(r.t, r.level, r.range, r.box, mps20).active
                val g = gap.update(r.t, r.range != null && r.range < need20, r.level == 1, mps20, on)
                val input = when {
                    on -> AlertTiers.Tier.IMMINENT
                    g.active && BannerHold.rank(raw) < BannerHold.rank(AlertTiers.Tier.ADVISORY) -> AlertTiers.Tier.ADVISORY
                    else -> raw
                }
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
    fun g7OneChimePerViolation() {
        val g = GapWarning()
        var chimes = 0
        fun at(t: Double, close: Boolean, mps: Double? = mps20, alarm: Boolean = false) =
            g.update(t, close, false, mps, alarm).also { if (it.chime) chimes++ }
        assertFalse(at(0.0, true).active)
        assertFalse("not yet 1 s", at(0.9, true).active)
        val on = at(1.0, true)
        assertTrue(on.active && on.gapStarted && on.chime)
        for (i in 11..80) at(i / 10.0, true)
        assertEquals("continued violation stays silent", 1, chimes)
        assertTrue("a short gap keeps it", at(9.0, false).gap)
        at(9.5, true)
        assertEquals(1, chimes)
        assertTrue(at(11.6, false).gapEnded)
        at(12.0, true)
        assertTrue(at(13.0, true).chime)
        assertEquals(2, chimes)
        assertFalse("standing", at(20.0, true, 1.0).active)
        assertFalse("unknown speed", at(25.0, true, null).active)
        val quiet = GapWarning()
        quiet.update(0.0, true, false, mps20, true)
        val duringAlarm = quiet.update(1.0, true, false, mps20, true)
        assertFalse(duringAlarm.chime || duringAlarm.active)
    }

    @Test
    fun theTtcLevelOneChimesAtOnceWithinThreeSecondsOnlyOnce() {
        val g = GapWarning()
        assertTrue(g.update(0.0, false, true, mps20, false).chime)
        g.update(0.5, false, false, mps20, false)
        assertFalse(g.update(1.0, false, true, mps20, false).chime)
        g.update(2.0, false, false, mps20, false)
        assertTrue(g.update(3.5, false, true, mps20, false).chime)
    }

    @Test
    fun theBoxRuleOnlyStandsInForAMissingRange() {
        assertFalse("lead at 6 m, big box", FieldAlarm().update(0.0, 0, 6.14, 0.6, mps20).active)
        assertTrue(FieldAlarm().update(0.0, 0, null, 0.6, mps20).active)
        assertTrue(FieldAlarm().update(0.0, 0, 2.9, 0.1, mps20).active)
    }

    @Test
    fun bannerWordsNameTheDistanceAndItsSource() {
        assertEquals("GIỮ KHOẢNG CÁCH  12 m / cần 35 m (luật)", FieldText.advisory(false, null, true, 12.2, 35.0, "vn_tt38_2024_art11"))
        assertEquals("GIỮ KHOẢNG CÁCH  6.0 m / cần 11 m (quy tắc 2 giây)", FieldText.advisory(false, null, true, 6.0, 11.1, "time_headway_2s"))
        assertEquals("CHÚ Ý XE TRƯỚC  2.1 s", FieldText.advisory(true, 2.1, true, 12.0, 35.0, "vn_tt38_2024_art11"))
        assertEquals("addendum_80n: no TTC above 2.7 s", "CHÚ Ý XE TRƯỚC", FieldText.advisory(true, 6.42, false, 2.4, null, "none"))
        assertEquals("CHÚ Ý XE TRƯỚC  2.7 s", FieldText.advisory(true, 2.7, false, 2.4, null, "none"))
        assertNull(FieldText.advisory(false, null, false, 12.0, 35.0, "none"))
        assertEquals("NGUY CƠ VA CHẠM  1.2 s", FieldText.imminent(1.2, 8.0))
        assertEquals("NGUY CƠ VA CHẠM  · CÁCH 2.0 m", FieldText.imminent(null, 2.0))
        assertEquals("NGUY CƠ VA CHẠM  · RẤT GẦN", FieldText.imminent(null, null))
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

    @Test
    fun noHoldBannerFollowsTheTierFrameByFrame() {   // addendum_80m (a)
        val b = BannerHold(downS = 0.0, numberS = 0.0)
        assertEquals(AlertTiers.Tier.IMMINENT, b.update(0.0, AlertTiers.Tier.IMMINENT, 1.2).tier)
        assertEquals("falls at once", AlertTiers.Tier.NONE, b.update(0.1, AlertTiers.Tier.NONE, null).tier)
        val h = BannerHold(downS = BannerHold.SHORT_DOWN_S, numberS = 0.0)   // addendum_80n: 0.5 s
        assertEquals(AlertTiers.Tier.ADVISORY, h.update(0.0, AlertTiers.Tier.ADVISORY, 2.4).tier)
        assertEquals("held 0.5 s", AlertTiers.Tier.ADVISORY, h.update(0.3, AlertTiers.Tier.NONE, null).tier)
        assertEquals(AlertTiers.Tier.NONE, h.update(0.5, AlertTiers.Tier.NONE, null).tier)
        assertEquals(AlertTiers.Tier.ADVISORY, b.update(0.2, AlertTiers.Tier.ADVISORY, 2.4).tier)
        assertEquals("number not held", 2.1, b.update(0.3, AlertTiers.Tier.ADVISORY, 2.1).ttcS!!, 0.0)
    }

    @Test
    fun bannerDistanceIsTheOneAtTheTierOnset() {   // addendum_80m (b)
        val o = OnsetValue()
        assertEquals(2.6, o.update(AlertTiers.Tier.IMMINENT, 2.6)!!, 0.0)
        assertEquals("a later lead's range is not shown", 2.6, o.update(AlertTiers.Tier.IMMINENT, 112.0)!!, 0.0)
        assertNull(o.update(AlertTiers.Tier.NONE, 50.0))
        assertEquals("new onset", 30.0, o.update(AlertTiers.Tier.ADVISORY, 30.0)!!, 0.0)
        assertEquals("tier change is a new onset", 9.0, o.update(AlertTiers.Tier.IMMINENT, 9.0)!!, 0.0)
        o.reset()
        assertEquals(4.0, o.update(AlertTiers.Tier.IMMINENT, 4.0)!!, 0.0)
    }
}
