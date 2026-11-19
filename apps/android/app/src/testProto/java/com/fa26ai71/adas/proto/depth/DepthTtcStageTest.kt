package com.fa26ai71.adas.proto.depth

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class DepthTtcStageTest {
    private val params = DepthTtcParams.parse(
        JSONObject(javaClass.classLoader!!.getResource("depth_ttc_golden.json")!!.readText()).getJSONObject("asset").toString(),
    )

    private fun car(id: Int, h: Double) = RangeInput(id, "car", 500.0, 200.0, 560.0, 200.0 + h)

    @Test
    fun v2mSubtractsBumperAndKeepsV2mForTheGate() {
        val st = DepthTtcStage(params, "v2m", "app", 721.5377, 172.854, 1.65, bumperM = 1.6)
        val r = st.apply(listOf(car(1, 50.0)), 1242, 375, appFy = 999.0, tS = 0.0).single()
        val z = 721.5377 * params.priorsM.getValue("Car") / 50.0
        assertEquals(z, r.v2mM!!, 1e-9)
        assertEquals(z - 1.6, r.rangeM!!, 1e-9)
        assertNull(r.ttcS)
    }

    @Test
    fun appRangeLeavesRangeToThePipeline() {
        val st = DepthTtcStage(params, "app", "ls5", null, null, null, bumperM = 1.6)
        assertNull(st.apply(listOf(car(1, 50.0)), 1920, 1080, 1278.0, 0.0).single().rangeM)
    }

    @Test
    fun classWithoutPriorGetsNoRangeAndNoTtc() {
        val st = DepthTtcStage(params, "v2m", "ls5", null, null, null, bumperM = 0.0)
        val r = st.apply(listOf(RangeInput(3, "traffic sign", 10.0, 10.0, 20.0, 30.0)), 1920, 1080, 1278.0, 0.0).single()
        assertNull(r.rangeM); assertNull(r.v2mM); assertNull(r.ttcS); assertEquals(0, r.level)
    }

    @Test
    fun ls5GivesTtcAfterFiveFramesOfAnApproachingCar() {
        val st = DepthTtcStage(params, "v2m", "ls5", 721.5377, 172.854, 1.65, bumperM = 0.0)
        var last: DepthTrack? = null
        for (k in 0 until 5) last = st.apply(listOf(car(7, 40.0 * (1 + 0.05 * k))), 1242, 375, 721.5377, k / 10.0).single()
        // ln h slope ~0.455 /s -> TTC = 1/s - 0.2 s ~ 2.0 s: Warning (<= 2.7 s), not Critical (<= 1.5 s)
        assertEquals(2.0, last!!.ttcS!!, 0.1)
        assertEquals(1, last.level)
    }
}
