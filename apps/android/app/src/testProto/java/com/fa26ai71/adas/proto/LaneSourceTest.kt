package com.fa26ai71.adas.proto

import com.fa26ai71.adas.marking.LaneInterpolator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** app_fps_protocol_v1 amendment 4 (L3): lane_source=last|hud, and the extras of L3 / B1 in FpsConfig. */
class LaneSourceTest {
    private val frameW = 1000
    private val frameH = 800
    private val ys = listOf(720f, 680f, 640f, 600f, 560f, 520f, 480f, 440f, 400f)

    private fun vline(x: Float): List<Pair<Float, Float>> = ys.map { x to it }

    /** two lane results 100 ms apart, both lanes drifting right by 40 px */
    private fun interpolator(): LaneInterpolator {
        val ip = LaneInterpolator()
        ip.push(listOf(vline(400f), vline(600f)), 0L)
        ip.push(listOf(vline(440f), vline(640f)), 100L)
        return ip
    }

    private val last = listOf(vline(440f), vline(640f))      // lastLanes = the newest lane result

    private fun car(id: Int, cx: Float, bottomY: Float, rangeM: Double) =
        Track(id, DetBox(cx - 20f, bottomY - 50f, cx + 20f, bottomY, 0.9f, 2, "car"), age = 0, hits = 3, rangeM = rangeM)

    // ---- decisionLanes

    @Test
    fun lastSourceKeepsTheLastResultAndHudSourceTheHudLanes() {
        val hud = interpolator().at(150L)
        assertSame(last, LaneSource.decisionLanes("last", last, hud))
        assertSame(hud, LaneSource.decisionLanes("hud", last, hud))
        assertEquals(setOf("last", "hud"), LaneSource.MODES)
    }

    @Test
    fun hudLanesAtFrameTimeAreBetweenTheTwoResults() {
        val hud = interpolator().at(150L)             // f = (150 - 100) / (100 - 0) = 0.5
        assertEquals(2, hud.size)
        assertEquals(420f, hud[0].first().first, 1e-3f)
        assertEquals(620f, hud[1].first().first, 1e-3f)
        assertTrue(hud != last)
    }

    // ---- the ego polygon at frame t

    @Test
    fun withHudTheEgoPolygonAtFrameTimeEqualsTheHudLanes() {
        val hud = interpolator().at(150L)
        val ego = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes("hud", last, hud), frameW, frameH)
        assertNotNull(ego)
        assertEquals(hud[0], ego!!.left)
        assertEquals(hud[1], ego.right)
    }

    @Test
    fun withLastTheEgoPolygonIsTheLastResultNotTheHudLanes() {
        val hud = interpolator().at(150L)
        val ego = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes("last", last, hud), frameW, frameH)
        assertNotNull(ego)
        assertEquals(last[0], ego!!.left)
        assertEquals(last[1], ego.right)
        assertTrue(ego.left != hud[0])
    }

    @Test
    fun theEgoPolygonFollowsTheHudFrameByFrame() {
        val ip = interpolator()
        var prevX = Float.NEGATIVE_INFINITY
        for (t in listOf(100L, 125L, 150L, 175L, 200L)) {
            val hud = ip.at(t)
            val ego = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes("hud", last, hud), frameW, frameH)!!
            assertEquals(hud[0], ego.left)
            assertEquals(hud[1], ego.right)
            assertTrue("moves right with the HUD at $t", ego.left.first().first > prevX)
            prevX = ego.left.first().first
        }
    }

    // ---- lead selection

    @Test
    fun leadIsChosenInTheHudPolygonOnlyWithHudSource() {
        // a car at x = 430 (bottom y 500, above the corridor fallback's narrow band): inside the HUD lanes at t = 150 (420..620),
        // outside the last result (440..640); the frame-centre corridor does not contain it either
        val hud = interpolator().at(150L)
        val tracks = listOf(car(1, 430f, 500f, 30.0))
        val egoHud = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes("hud", last, hud), frameW, frameH)
        val egoLast = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes("last", last, hud), frameW, frameH)
        assertEquals(1, LeadSelector.select(tracks, egoHud, frameW, frameH, 0.45f)?.id)
        assertNull(LeadSelector.select(tracks, egoLast, frameW, frameH, 0.45f))
    }

    @Test
    fun leadOutsideBothPolygonsIsNeverSelected() {
        val hud = interpolator().at(150L)
        val tracks = listOf(car(1, 900f, 500f, 30.0))
        for (mode in listOf("last", "hud")) {
            val ego = LeadSelector.egoLaneFromUfld(LaneSource.decisionLanes(mode, last, hud), frameW, frameH)
            assertNull(mode, LeadSelector.select(tracks, ego, frameW, frameH, 0.45f))
        }
    }

    // ---- FpsConfig: lane_source and box_smooth

    @Test
    fun laneSourceDefaultsToLastAndParses() {
        assertEquals("last", FpsConfig().laneSource)
        assertEquals("last", FpsConfig.fromExtras(emptyMap()).laneSource)
        assertEquals("hud", FpsConfig.fromExtras(mapOf("lane_source" to "hud")).laneSource)
        assertEquals("hud", FpsConfig.fromExtras(mapOf("lane_source" to "hud")).toJson().getString("lane_source"))
        assertEquals("last", FpsConfig().toJson().getString("lane_source"))
        assertTrue(FpsConfig.KEYS.contains("lane_source"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun laneSourceRejectsUnknown() { FpsConfig.fromExtras(mapOf("lane_source" to "raw")) }

    @Test
    fun boxSmoothDefaultsOffAndParses() {
        assertEquals("off", FpsConfig().boxSmooth)
        assertEquals(false, FpsConfig().boxSmoothOn)
        assertEquals("off", FpsConfig.fromExtras(emptyMap()).boxSmooth)
        val on = FpsConfig.fromExtras(mapOf("box_smooth" to "on"))
        assertEquals("on", on.boxSmooth)
        assertEquals(true, on.boxSmoothOn)
        assertEquals("on", on.toJson().getString("box_smooth"))
        assertTrue(FpsConfig.KEYS.contains("box_smooth"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun boxSmoothRejectsUnknown() { FpsConfig.fromExtras(mapOf("box_smooth" to "yes")) }

    @Test
    fun f16ExtrasTogetherParseAndTheDefaultsStayTheCurrentBehaviour() {
        val c = FpsConfig.fromExtras(mapOf(
            "lane_every" to "speed", "lane_smooth" to "v3", "lane_curve" to "on",
            "lane_source" to "hud", "lane_every_max" to "4", "box_smooth" to "on",
        ))
        assertEquals(FpsConfig(
            laneEvery = FpsConfig.LANE_EVERY_SPEED, laneSmooth = "v3", laneLog = true, laneCurve = "on",
            laneSource = "hud", laneEveryMax = 4, boxSmooth = "on",
        ), c)
        val d = FpsConfig.fromExtras(emptyMap())
        assertEquals("last", d.laneSource)
        assertEquals(0, d.laneEveryMax)
        assertEquals("off", d.boxSmooth)
        assertEquals(FpsConfig(), d)
    }
}
