package com.fa26ai71.adas.proto.depth

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.abs
import kotlin.math.max

/**
 * Kotlin port vs the Python reference (dtt + ADAS_Pipeline_v1 RangeTTC/GroundFusion) on KITTI Tracking GT boxes,
 * golden from scripts/phone/make_depth_ttc_golden.py. rtol 1e-6 (app_test_protocol_v1). The last sequence runs with a wrong
 * camera height so FUc reaches offset_rejected; every sequence starts in warmup (< 200 usable detections).
 */
class DepthTtcGoldenTest {
    private val golden = JSONObject(javaClass.classLoader!!.getResource("depth_ttc_golden.json")!!.readText())
    private val params = DepthTtcParams.parse(golden.getJSONObject("asset").toString())

    private fun close(what: String, want: Any?, got: Double?) {
        if (want == null || want == JSONObject.NULL) {
            if (got != null) fail("$what: want null, got $got")
            return
        }
        val w = (want as Number).toDouble()
        if (got == null) fail("$what: want $w, got null")
        assertTrue("$what: want $w got $got", abs(got!! - w) <= 1e-6 * max(abs(w), 1e-3))
    }

    @Test
    fun portMatchesPythonReferenceOnEverySequence() {
        val seqs = golden.getJSONArray("sequences")
        val seen = mutableSetOf<String>()
        var n = 0
        for (s in 0 until seqs.length()) {
            val seq = seqs.getJSONObject(s)
            val calib = seq.getJSONObject("calib")
            val cam = CamIntrinsics(calib.getDouble("fy"), calib.getDouble("cy"), seq.getInt("img_h"), seq.getDouble("cam_h"))
            val v2m = RangeV2M(params)
            val fuc = RangeFuc(params)
            val ls5 = TtcLs5(params.ttc)
            val ekf = TtcEkfH(params.ttc)
            val frames: JSONArray = seq.getJSONArray("frames")
            for (f in 0 until frames.length()) {
                val fr = frames.getJSONObject(f)
                val frame = fr.getInt("frame")
                val objs = fr.getJSONArray("objects")
                val ins = (0 until objs.length()).map { i ->
                    val o = objs.getJSONObject(i)
                    val b = o.getJSONArray("box")
                    RangeInput(o.getInt("track_id"), o.getString("cls"), b.getDouble(0), b.getDouble(1), b.getDouble(2), b.getDouble(3))
                }
                val zv = v2m.estimate(ins, cam)
                val zf = fuc.estimate(ins, cam)
                val ttcIn = ins.mapIndexed { i, r -> TtcInput(r.trackId, r.cls, r.x1, r.y1, r.x2, r.y2, zv[i].rangeM!!) }
                val tl = ls5.update(frame, ttcIn)
                val te = ekf.update(frame, ttcIn)
                for (i in ins.indices) {
                    val o = objs.getJSONObject(i)
                    val tag = "seq ${seq.getString("seq")} frame $frame track ${ins[i].trackId}"
                    close("$tag v2m", o.opt("v2m_z"), zv[i].rangeM)
                    close("$tag fuc", o.opt("fuc_z"), zf[i].rangeM)
                    assertEquals("$tag fuc_status", o.optString("fuc_status"), zf[i].fucStatus)
                    seen += zf[i].fucStatus!!
                    close("$tag ls5 ttc", o.opt("ls5_ttc"), tl[i].ttcS)
                    assertEquals("$tag ls5 level", o.getInt("ls5_level"), tl[i].level)
                    close("$tag ekf ttc", o.opt("ekf_h_ttc"), te[i].ttcS)
                    assertEquals("$tag ekf level", o.getInt("ekf_h_level"), te[i].level)
                    close("$tag ekf rate", o.opt("ekf_h_rate"), te[i].rate)
                    n++
                }
            }
        }
        assertEquals(setOf("warmup", "fused", "offset_rejected"), seen)
        assertTrue("objects compared $n", n > 3000)
    }

    @Test
    fun shortTrackHasNoLs5Ttc() {
        val ls5 = TtcLs5(params.ttc)
        for (f in 0 until 4) {
            val r = ls5.update(f, listOf(TtcInput(1, "car", 100.0, 100.0, 140.0, 130.0 + 3 * f, 20.0)))
            assertEquals(null, r[0].ttcS)
            assertEquals(0, r[0].level)
        }
    }
}
