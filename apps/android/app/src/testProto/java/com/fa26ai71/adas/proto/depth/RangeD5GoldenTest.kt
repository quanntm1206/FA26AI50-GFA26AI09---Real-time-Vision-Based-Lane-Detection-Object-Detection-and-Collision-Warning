package com.fa26ai71.adas.proto.depth

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.max

/**
 * Kotlin port of Khang's D5 depth (dtt.v13.online.OnlineDepth mode "math") vs the Python reference, golden from
 * scripts/phone/make_d5_golden.py (one phone run window, A73 intrinsics): D4 z / sigma 1e-9 relative, D5 z 1e-6 relative, the
 * self-calibrated D4 offset of the camera after every frame 1e-9, calibrated flag; plus pyFloatStr and the unchanged v2m stage.
 */
class RangeD5GoldenTest {
    private val golden = JSONObject(javaClass.classLoader!!.getResource("d5_golden.json")!!.readText())
    private val params = D5Params.parse(File("src/proto/assets/d5_v13.json").readText())
    private val depthParams = DepthTtcParams.parse(
        JSONObject(javaClass.classLoader!!.getResource("depth_ttc_golden.json")!!.readText()).getJSONObject("asset").toString(),
    )

    /** JSON number, null (= NaN in the fixture), or the literals NaN / Infinity some writers emit, as a Double. */
    private fun toD(v: Any?): Double = when (v) {
        null, JSONObject.NULL -> Double.NaN
        is Number -> v.toDouble()
        is String -> v.toDouble()
        else -> fail("not a number: $v").let { Double.NaN }
    }

    private fun num(a: JSONArray, i: Int): Double = toD(a.opt(i))

    private fun close(what: String, want: Double, got: Double, tol: Double) {
        if (want.isNaN()) {
            assertTrue("$what: want NaN, got $got", got.isNaN())
            return
        }
        assertTrue("$what: want $want got $got", abs(got - want) <= tol * max(abs(want), 1e-3))
    }

    @Test
    fun portMatchesPythonReferenceFrameByFrame() {
        val c = golden.getJSONObject("cam")
        val cam = D5Cam(c.getDouble("fx"), c.getDouble("fy"), c.getDouble("cx"), c.getDouble("cy"), c.getDouble("img_w"), c.getDouble("img_h"))
        val key = cameraKey(cam.fy, cam.cy)
        assertEquals("1278.317_540.0", key)
        val r = RangeD5(params, golden.getDouble("fps"))
        val frames = golden.getJSONArray("frames")
        var objects = 0
        var calibratedFrames = 0
        for (fi in 0 until frames.length()) {
            val f = frames.getJSONObject(fi)
            val t = f.getDouble("t")
            val os = f.getJSONArray("objs")
            val objs = (0 until os.length()).map { i ->
                val o = os.getJSONArray(i)
                D5Object(o.getInt(0), o.getString(1), num(o, 2), num(o, 3), num(o, 4), num(o, 5))
            }
            val z5 = r.estimate(t, objs, cam)
            val d4 = f.getJSONArray("d4")
            val d5 = f.getJSONArray("d5")
            assertEquals("frame $fi objects", objs.size, d4.length())
            assertEquals("frame $fi d5 size", objs.size, z5.size)
            for (i in objs.indices) {
                val tag = "frame $fi t=$t track ${objs[i].trackId}"
                val w4 = d4.getJSONArray(i)
                close("$tag D4 z", num(w4, 0), r.lastD4[i].first, 1e-9)
                close("$tag D4 sigma", num(w4, 1), r.lastD4[i].second, 1e-9)
                close("$tag D5 z", toD(d5.opt(i)), z5[i], 1e-6)
                objects++
            }
            val wantOff = f.getJSONObject("offsets").getJSONObject("D4")
            val gotOff = r.offsets()[key]
            if (wantOff.has(key)) {
                assertNotNull("frame $fi offset $key missing", gotOff)
                close("frame $fi offset $key", toD(wantOff.opt(key)), gotOff!!, 1e-9)
            } else {
                assertNull("frame $fi offset $key unexpected", gotOff)
            }
            assertEquals("frame $fi calibrated", f.getBoolean("calibrated"), r.calibrated)
            if (r.calibrated) calibratedFrames++
            r.prune(t, 1.0)
        }
        assertTrue("objects compared $objects", objects > 0)
        assertTrue("calibrated frames $calibratedFrames", calibratedFrames > 0)
    }

    @Test
    fun pyFloatStrMatchesPythonRepr() {
        assertEquals("540.0", pyFloatStr(540.0))
        assertEquals("1278.317", pyFloatStr(npRound3(1278.3168)))
        assertEquals("172.854", pyFloatStr(npRound3(172.854)))
        assertEquals("721.538", pyFloatStr(npRound3(721.5377)))
        assertEquals("1278.317_540.0", cameraKey(2663.16 * 1920 / 4000, 540.0))
        assertEquals("721.538_172.854", cameraKey(721.5377, 172.854))
        assertEquals("0.1", pyFloatStr(0.1))
        assertEquals("100.0", pyFloatStr(100.0))
        assertEquals("-0.5", pyFloatStr(-0.5))
        assertEquals("0.0001", pyFloatStr(0.0001))
        assertEquals("1e-05", pyFloatStr(0.00001))
        assertEquals("1000000000000000.0", pyFloatStr(1e15))
        assertEquals("1e+16", pyFloatStr(1e16))
        assertEquals("1.2345678901234568e+17", pyFloatStr(123456789012345678.0))
        assertEquals("0.0", pyFloatStr(0.0))
        assertEquals("-0.0", pyFloatStr(-0.0))
    }

    @Test
    fun nanMedianMatchesNumpy() {
        assertEquals(2.5, LadderD4.nanMedian(listOf(Double.NaN, 1.0, 3.0, 2.0, 10.0)), 0.0)
        assertEquals(3.0, LadderD4.nanMedian(listOf(5.0, Double.NaN, 1.0, 3.0)), 0.0)
        assertTrue(LadderD4.nanMedian(listOf(Double.NaN)).isNaN())
    }

    @Test
    fun v2mStageEqualsRangeV2mDirectly() {
        val objs = listOf(
            RangeInput(1, "car", 100.0, 200.0, 180.0, 260.0),
            RangeInput(2, "car", 500.0, 150.0, 540.0, 190.0),
            RangeInput(3, "traffic sign", 10.0, 10.0, 20.0, 30.0),
        )
        val st = DepthTtcStage(depthParams, "v2m", "app", 721.5377, 172.854, 1.65, bumperM = 1.6)
        val out = st.apply(objs, 1242, 375, appFy = 999.0, tS = 0.0)
        val want = RangeV2M(depthParams).estimate(objs, CamIntrinsics(721.5377, 172.854, 375, 1.65))
        assertEquals(3, out.size)
        for (i in objs.indices) {
            val w = want[i].rangeM
            if (w == null) {
                assertNull(out[i].v2mM); assertNull(out[i].rangeM)
            } else {
                assertEquals(w, out[i].v2mM!!, 0.0)
                assertEquals(w - 1.6, out[i].rangeM!!, 1e-12)
            }
            assertNull(out[i].fucStatus)
        }
        assertNotNull(out[0].v2mM)
        assertNull(out[2].v2mM)
    }

    @Test
    fun d5StageKeepsV2mForTheGateAndMapsClasses() {
        val objs = listOf(
            RangeInput(1, "car", 800.0, 400.0, 1000.0, 500.0),
            RangeInput(2, "traffic sign", 10.0, 10.0, 20.0, 30.0),
        )
        val st = DepthTtcStage(depthParams, "d5", "app", 1278.317, 540.0, null, bumperM = 1.6, d5 = params)
        val out = st.apply(objs, 1920, 1080, appFy = 999.0, tS = 0.0)
        val v2m = RangeV2M(depthParams).estimate(objs, CamIntrinsics(1278.317, 540.0, 1080, 1.65))
        assertEquals(v2m[0].rangeM!!, out[0].v2mM!!, 0.0)
        assertEquals("d5_warmup", out[0].fucStatus)
        assertEquals("d5_warmup", out[1].fucStatus)
        // the first frame of a track has D5 z = D4 z (c is initialised from the depth measurement)
        val z = out[0].rangeM!! + 1.6
        assertTrue("z $z", z > 5.0 && z < 60.0)
        assertNull(out[1].rangeM)
        assertNull(out[1].v2mM)
    }

    @Test
    fun d5StageNeedsParams() {
        try {
            DepthTtcStage(depthParams, "d5", "app", null, null, null, bumperM = 0.0)
            fail("expected IllegalArgumentException")
        } catch (e: IllegalArgumentException) {
            assertNotNull(e.message)
        }
    }

    @Test
    fun d5RangeIsAcceptedByRunConfig() {
        assertEquals("d5", com.fa26ai71.adas.proto.RunConfig.fromExtras(mapOf("range" to "d5")).range)
    }
}
