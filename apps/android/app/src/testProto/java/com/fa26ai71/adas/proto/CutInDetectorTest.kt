package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * app_fps_protocol_v1 amendment 5, CI: CutInDetector on hand-made sequences. Ego lane = two vertical lines x = 300 and x = 700 (400 px =
 * 3.5 m, 0.00875 m/px), frames 0.125 s apart (exact in binary, so the 1 s release is exact).
 */
class CutInDetectorTest {
    private val ego = LaneBoundary(
        left = listOf(300f to 100f, 300f to 700f),
        right = listOf(700f to 100f, 700f to 700f),
    )
    private val dt = 0.125
    private val mPerPx = 3.5 / 400.0

    private fun tr(id: Int, x: Float, range: Double? = 20.0, ttc: Double? = null, sampled: Boolean = true) =
        CutInTrack(id, x, 500f, range, ttc, sampled)

    /** Left adjacent lane, closing 18 px per frame (144 px/s = 1.26 m/s) from 108 px outside: d = 108 - 18 i px. */
    private fun closingLeftX(i: Int) = 300f - (108 - 18 * i)

    // ---- constants

    @Test
    fun registeredConstants() {
        assertEquals(1.0, CutInDetector.TLC_MAX_S, 0.0)
        assertEquals(30.0, CutInDetector.RANGE_MAX_M, 0.0)
        assertEquals(3.0, CutInDetector.TTC_MAX_S, 0.0)
        assertEquals(3, CutInDetector.CONFIRM_FRAMES)
        assertEquals(0.6, CutInDetector.HISTORY_S, 0.0)
        assertEquals(3.5, CutInDetector.LANE_WIDTH_M, 0.0)
    }

    // ---- lateral gap

    @Test
    fun lateralGapIsPositiveOutsideAndNonPositiveInside() {
        assertEquals(100 * mPerPx, CutInDetector.lateralGapM(ego, 200f, 500f)!!, 1e-9)    // left of the left boundary
        assertEquals(50 * mPerPx, CutInDetector.lateralGapM(ego, 750f, 500f)!!, 1e-9)     // right of the right boundary
        assertEquals(-100 * mPerPx, CutInDetector.lateralGapM(ego, 400f, 500f)!!, 1e-9)   // inside, nearer to the left boundary
        assertEquals(-50 * mPerPx, CutInDetector.lateralGapM(ego, 650f, 500f)!!, 1e-9)    // inside, nearer to the right boundary
        assertTrue(CutInDetector.lateralGapM(ego, 300f, 500f)!! <= 0.0)                    // on the boundary
    }

    @Test
    fun lateralGapScalesWithTheLaneWidthAtThatY() {
        // lane 100 px wide at y = 300 (3.5 m): a box 50 px outside is 1.75 m away; at y = 600 the lane is 400 px wide
        val narrow = LaneBoundary(
            left = listOf(450f to 300f, 300f to 600f),
            right = listOf(550f to 300f, 700f to 600f),
        )
        assertEquals(1.75, CutInDetector.lateralGapM(narrow, 400f, 300f)!!, 1e-6)
        assertEquals(0.4375, CutInDetector.lateralGapM(narrow, 250f, 600f)!!, 1e-6)
    }

    @Test
    fun lateralGapIsNullWithoutLaneWidth() {
        val degenerate = LaneBoundary(left = listOf(300f to 100f, 300f to 700f), right = listOf(300f to 100f, 300f to 700f))
        assertNull(CutInDetector.lateralGapM(degenerate, 200f, 500f))
        assertNull(CutInDetector.lateralGapM(LaneBoundary(emptyList(), ego.right), 200f, 500f))
    }

    // ---- slope / TLC

    @Test
    fun slopeIsTheLeastSquaresSlopeAndNeedsThreeSamples() {
        assertEquals(-2.0, CutInDetector.slope(listOf(0.0, 0.1, 0.2), listOf(1.0, 0.8, 0.6))!!, 1e-9)
        assertNull(CutInDetector.slope(listOf(0.0, 0.1), listOf(1.0, 0.8)))
        assertNull(CutInDetector.slope(listOf(1.0, 1.0, 1.0), listOf(1.0, 0.8, 0.6)))
    }

    @Test
    fun tlcOnlyWhenClosing() {
        assertEquals(0.5, CutInDetector.timeToLineCrossingS(listOf(0.0, 0.1, 0.2), listOf(1.2, 1.1, 1.0), 0.5)!!, 1e-9)
        assertNull(CutInDetector.timeToLineCrossingS(listOf(0.0, 0.1, 0.2), listOf(1.0, 1.1, 1.2), 1.2))
        assertNull(CutInDetector.timeToLineCrossingS(listOf(0.0, 0.1, 0.2), listOf(1.0, 1.0, 1.0), 1.0))
    }

    // ---- detector sequences

    @Test
    fun closingTrackWarnsOnTheThirdConsecutiveCandidateFrame() {
        val det = CutInDetector()
        val seen = (0..7).map { i -> det.update(i * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = null) }
        // frames 0, 1: fewer than 3 samples (no slope); frames 2, 3, 4 are the 3 candidate frames -> warning on frame 4
        for (i in 0..3) assertTrue("frame $i", seen[i].ids.isEmpty() && seen[i].started.isEmpty())
        assertEquals(listOf(1), seen[4].ids)
        assertEquals(1, seen[4].started.size)
        val ev = seen[4].started[0]
        assertEquals(1, ev.trackId)
        assertEquals(4 * dt, ev.tS, 1e-9)
        assertEquals(36 * mPerPx / 1.26, ev.tlcS, 1e-6)   // d = 36 px, closing at 144 px/s
        assertEquals(20.0, ev.rangeM!!, 0.0)
        // the warning is kept and is one event only
        for (i in 5..7) {
            assertEquals(listOf(1), seen[i].ids)
            assertTrue(seen[i].started.isEmpty())
        }
    }

    @Test
    fun warningIsKeptOneSecondAfterTheLineIsCrossedThenReleased() {
        val det = CutInDetector()
        var events = 0
        val idsPerFrame = (0..20).map { i ->
            // d <= 0 from frame 6 on (x = 300 + 18 (i - 6): inside the lane)
            val x = if (i <= 6) closingLeftX(i) else 300f + 18f * (i - 6)
            val f = det.update(i * dt, ego, listOf(tr(1, x)), leadId = null)
            events += f.started.size
            f.ids
        }
        assertEquals(1, events)
        // d <= 0 first at frame 6 (t = 0.75 s): released 1 s later, at t = 1.75 s = frame 14
        for (i in 4..13) assertEquals("frame $i", listOf(1), idsPerFrame[i])
        for (i in 14..20) assertTrue("frame $i", idsPerFrame[i].isEmpty())
    }

    @Test
    fun cutInTrackThatBecomesTheLeadKeepsItsWarning() {
        val det = CutInDetector()
        for (i in 0..4) det.update(i * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = null)
        val f = det.update(5 * dt, ego, listOf(tr(1, closingLeftX(5))), leadId = 1)
        assertEquals(listOf(1), f.ids)
    }

    @Test
    fun parallelTrackNeverWarns() {
        val det = CutInDetector()
        for (i in 0..40) {
            val f = det.update(i * dt, ego, listOf(tr(1, 200f), tr(2, 800f)), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty() && f.started.isEmpty())
        }
    }

    @Test
    fun trackMovingAwayNeverWarns() {
        val det = CutInDetector()
        for (i in 0..20) {
            val f = det.update(i * dt, ego, listOf(tr(1, 250f - 10f * i)), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty())
        }
    }

    @Test
    fun farTrackNeverWarns() {
        val det = CutInDetector()
        for (i in 0..7) {
            val f = det.update(i * dt, ego, listOf(tr(1, closingLeftX(i), range = 80.0, ttc = null)), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty() && f.started.isEmpty())
        }
        val det2 = CutInDetector()
        for (i in 0..7) {
            // range far and the track ttc above 3 s
            val f = det2.update(i * dt, ego, listOf(tr(1, closingLeftX(i), range = 80.0, ttc = 3.5)), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty())
        }
        val det3 = CutInDetector()
        for (i in 0..7) {
            // unknown range and no ttc
            assertTrue(det3.update(i * dt, ego, listOf(tr(1, closingLeftX(i), range = null, ttc = null)), leadId = null).ids.isEmpty())
        }
    }

    @Test
    fun trackTtcAtThreeSecondsWarnsWithoutRange() {
        val det = CutInDetector()
        val seen = (0..5).map { i -> det.update(i * dt, ego, listOf(tr(1, closingLeftX(i), range = 80.0, ttc = 3.0)), leadId = null) }
        assertEquals(listOf(1), seen[4].ids)
        assertEquals(80.0, seen[4].started[0].rangeM!!, 0.0)
    }

    @Test
    fun slowClosingTrackWithTlcOverOneSecondNeverWarns() {
        // 4 px per frame = 32 px/s = 0.28 m/s from 150 px (1.31 m): TLC = 4.7 s
        val det = CutInDetector()
        for (i in 0..20) {
            val f = det.update(i * dt, ego, listOf(tr(1, 300f - (150 - 4 * i))), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty())
        }
    }

    @Test
    fun trackBeyondTheAdjacentLaneNeverWarns() {
        // closing 40 px per frame (2.8 m/s) from 400 px (3.5 m): TLC <= 1 s from the third frame on, but d stays above 1.75 m (200 px)
        val det = CutInDetector()
        for (i in 0..4) {
            val f = det.update(i * dt, ego, listOf(tr(1, 300f - (400 - 40 * i))), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty() && f.started.isEmpty())
        }
    }

    @Test
    fun noEgoLaneGivesNoCutIn() {
        val det = CutInDetector()
        for (i in 0..10) {
            val f = det.update(i * dt, null, listOf(tr(1, closingLeftX(i))), leadId = null)
            assertTrue("frame $i", f.ids.isEmpty() && f.started.isEmpty())
        }
    }

    @Test
    fun lostEgoLaneRestartsTheConfirmation() {
        val det = CutInDetector()
        for (i in 0..3) det.update(i * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = null)   // 2 candidate frames so far
        det.update(4 * dt, null, listOf(tr(1, closingLeftX(4))), leadId = null)                   // lane lost: counters and history cleared
        val f5 = det.update(5 * dt, ego, listOf(tr(1, closingLeftX(5))), leadId = null)
        assertTrue(f5.ids.isEmpty())
    }

    @Test
    fun leadIsNeverACandidate() {
        val det = CutInDetector()
        for (i in 0..10) {
            val f = det.update(i * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = 1)
            assertTrue("frame $i", f.ids.isEmpty() && f.started.isEmpty())
        }
    }

    @Test
    fun rightSideIsSymmetric() {
        val det = CutInDetector()
        val seen = (0..5).map { i -> det.update(i * dt, ego, listOf(tr(7, 700f + (108 - 18 * i))), leadId = null) }
        assertEquals(listOf(7), seen[4].ids)
        assertEquals(1, seen[4].started.size)
    }

    @Test
    fun predictedFramesGiveNoSampleAndDoNotBreakTheConfirmation() {
        val det = CutInDetector()
        // detector frames at 0, 2, 4, 6, 8 (the frames between are predicted: present, not sampled); closing 12 px per frame
        val seen = (0..9).map { i ->
            val sampled = i % 2 == 0
            det.update(i * dt, ego, listOf(tr(1, 300f - maxOf(108f - 12f * i, 1f), sampled = sampled)), leadId = null)
        }
        // samples at frames 0, 2: no slope; candidates at the sampled frames 4, 6, 8 -> warning on frame 8, kept on the predicted frame 9
        for (i in 0..7) assertTrue("frame $i", seen[i].ids.isEmpty())
        assertEquals(listOf(1), seen[8].ids)
        assertEquals(listOf(1), seen[9].ids)
        assertEquals(1, seen.sumOf { it.started.size })
    }

    @Test
    fun goneTrackIsForgottenAndCanWarnAgain() {
        val det = CutInDetector()
        fun run(): Int {
            var n = 0
            for (i in 0..7) n += det.update(i * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = null).started.size
            return n
        }
        assertEquals(1, run())
        // track absent for a frame: its state is dropped; the same id coming back is a new crossing
        val gone = det.update(8 * dt, ego, emptyList(), leadId = null)
        assertTrue(gone.ids.isEmpty())
        var second = 0
        for (i in 0..7) second += det.update((9 + i) * dt, ego, listOf(tr(1, closingLeftX(i))), leadId = null).started.size
        assertEquals(1, second)
    }

    @Test
    fun twoTracksAreIndependent() {
        val det = CutInDetector()
        var last: CutInFrame? = null
        for (i in 0..5) last = det.update(i * dt, ego, listOf(tr(1, closingLeftX(i)), tr(2, 150f)), leadId = null)
        assertEquals(listOf(1), last!!.ids)
    }

    // ---- events.csv row of WarningEvents

    @Test
    fun cutInRowIsKindCutinWithTrackTlcRange() {
        val row = WarningEvents.cutInRow(123L, CutInEvent(5, 1.5, 0.4, 18.25))
        assertEquals(123L, row.tNs)
        assertEquals("cutin", row.kind)
        assertEquals("track=5;tlc=0.400;range=18.25", row.detail)
        assertEquals("track=5;tlc=0.400;range=", WarningEvents.cutInDetail(5, 0.4, null))
        assertTrue(!row.detail.contains(','))
    }
}
