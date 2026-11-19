package com.fa26ai71.adas.marking

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Shared fixtures of the Python mirrors (scripts/phone/lane_mirror.py, checked by tests/phone/test_lane_mirror.py) against the
 * Kotlin classes UfldV2Decoder, LaneSmoother and LaneInterpolator, and (amendment 4) LaneCurve and LaneSmootherV3, and (amendment 4b)
 * LaneRowFilter and LaneOcclusion, and (amendment 5) the decoder window and LaneHudSmoother, and (amendment 6) VanishingPoint,
 * VirtualLane and LanePlausibility: same input, same output within the fixture tolerance (0.5 px).
 * Fixture file: src/test/resources/lane_mirror_fixtures_v1.json (format described in its "note").
 */
class LaneMirrorFixtureTest {
    private val fx: JSONObject = JSONObject(
        String(javaClass.classLoader!!.getResourceAsStream("lane_mirror_fixtures_v1.json")!!.readBytes()),
    )
    private val tol = fx.getDouble("tolerance_px")

    private fun pts(a: JSONArray): List<Pair<Float, Float>> =
        (0 until a.length()).map { i -> a.getJSONArray(i).let { it.getDouble(0).toFloat() to it.getDouble(1).toFloat() } }

    private fun lanes(a: JSONArray): List<List<Pair<Float, Float>>> = (0 until a.length()).map { pts(a.getJSONArray(it)) }

    private fun assertLanes(name: String, expected: JSONArray, actual: List<List<Pair<Float, Float>>>) {
        assertEquals("$name: lane count", expected.length(), actual.size)
        for (l in actual.indices) {
            val e = pts(expected.getJSONArray(l))
            assertEquals("$name: lane $l point count", e.size, actual[l].size)
            for (i in e.indices) {
                assertEquals("$name: lane $l point $i x", e[i].first.toDouble(), actual[l][i].first.toDouble(), tol)
                assertEquals("$name: lane $l point $i y", e[i].second.toDouble(), actual[l][i].second.toDouble(), tol)
            }
        }
    }

    @Test
    fun decoderMatchesFixtures() {
        val cases = fx.getJSONArray("decoder")
        assertTrue(cases.length() >= 5)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val lanes = case.getInt("lanes")
            val rows = case.getInt("rows")
            val grid = case.getInt("grid")
            val locN = lanes * rows * grid
            val logits = FloatArray(locN + lanes * rows * 2)
            java.util.Arrays.fill(logits, 0, locN, case.getDouble("fill").toFloat())
            for (j in 0 until lanes * rows) { logits[locN + 2 * j] = 5f; logits[locN + 2 * j + 1] = -5f }
            val cells = case.getJSONArray("cells")
            for (i in 0 until cells.length()) {
                val e = cells.getJSONArray(i)
                logits[(e.getInt(0) * rows + e.getInt(1)) * grid + e.getInt(2)] = e.getDouble(3).toFloat()
            }
            val exist = case.getJSONArray("exist")
            for (i in 0 until exist.length()) {
                val e = exist.getJSONArray(i)
                val at = locN + (e.getInt(0) * rows + e.getInt(1)) * 2
                logits[at] = e.getDouble(2).toFloat()
                logits[at + 1] = e.getDouble(3).toFloat()
            }
            val out = UfldV2Decoder.decode(
                logits, lanes = lanes, rows = rows, grid = grid, minPoints = case.getInt("min_points"), window = case.optInt("window", 1),
            )
            assertLanes(name, case.getJSONArray("expected"), out.map { ln -> ln.map { (x, y) -> x.toFloat() to y.toFloat() } })
        }
    }

    @Test
    fun smootherMatchesFixtures() {
        val cases = fx.getJSONArray("smoother")
        assertTrue(cases.length() >= 5)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val p = case.getJSONObject("params")
            val s = LaneSmoother(
                alpha = p.getDouble("alpha").toFloat(),
                matchPx = p.getDouble("match_px").toFloat(),
                holdMs = p.getLong("hold_ms"),
                growRate = p.getDouble("grow_rate").toFloat(),
            )
            val steps = case.getJSONArray("steps")
            val expected = case.getJSONArray("expected")
            assertEquals("$name: steps vs expected", steps.length(), expected.length())
            for (i in 0 until steps.length()) {
                val st = steps.getJSONObject(i)
                val out = s.smooth(lanes(st.getJSONArray("lanes")), st.getLong("t_ms"))
                assertLanes("$name step $i", expected.getJSONArray(i), out)
            }
        }
    }

    @Test
    fun curveMatchesFixtures() {
        val cases = fx.getJSONArray("curve")
        assertTrue(cases.length() >= 3)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            var curve = curveOf(case)
            if (case.has("to_image")) {
                val m = case.getJSONObject("to_image")
                curve = curve.toImage(m.getDouble("sx"), m.getDouble("sy"), m.getDouble("x0"), m.getDouble("y0"))
            }
            val xs = case.getJSONArray("x_at")
            for (i in 0 until xs.length()) {
                val q = xs.getJSONArray(i)
                assertEquals("$name: x(${q.getDouble(0)})", q.getDouble(1), curve.x(q.getDouble(0)), tol)
            }
            assertLanes(name, JSONArray().put(case.getJSONArray("expected")), listOf(curve.sample(case.getDouble("step_px").toFloat())))
        }
    }

    @Test
    fun smootherV3MatchesFixtures() {
        val cases = fx.getJSONArray("smoother_v3")
        assertTrue(cases.length() >= 8)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val p = case.getJSONObject("params")
            val s = LaneSmootherV3(
                holdMs = p.getLong("hold_ms"),
                growRate = p.getDouble("grow_rate").toFloat(),
                shrinkRate = p.getDouble("shrink_rate").toFloat(),
                gatePx = p.getDouble("gate_px").toFloat(),
                yRefFrac = p.getDouble("y_ref_frac").toFloat(),
            )
            val ctx = case.getJSONObject("context")
            val steps = case.getJSONArray("steps")
            val expected = case.getJSONArray("expected")
            assertEquals("$name: steps vs expected", steps.length(), expected.length())
            for (i in 0 until steps.length()) {
                val st = steps.getJSONObject(i)
                val cs = st.getJSONArray("curves")
                val curves = (0 until cs.length()).map { curveOf(cs.getJSONObject(it)) }
                val out = s.smooth(
                    curves, st.getLong("t_ms"), ctx.getDouble("image_w").toFloat(), ctx.getDouble("crop_top").toFloat(),
                    ctx.getDouble("crop_h").toFloat(),
                )
                assertLanes("$name step $i", expected.getJSONArray(i), out)
            }
        }
    }

    @Test
    fun rowFilterMatchesFixtures() {
        val cases = fx.getJSONArray("row_filter")
        assertTrue(cases.length() >= 5)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val out = LaneRowFilter.filter(lanes(case.getJSONArray("lanes")), case.getDouble("cell_px").toFloat())
            assertLanes(name, case.getJSONArray("expected"), out)
        }
    }

    @Test
    fun occlusionMatchesFixtures() {
        val cases = fx.getJSONArray("occlusion")
        assertTrue(cases.length() >= 6)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val bs = case.getJSONArray("boxes")
            val boxes = (0 until bs.length()).map { i ->
                val b = bs.getJSONArray(i)
                OcclusionBox(
                    b.getDouble(0).toFloat(), b.getDouble(1).toFloat(), b.getDouble(2).toFloat(), b.getDouble(3).toFloat(),
                    b.getDouble(4).toFloat(), b.getString(5),
                )
            }
            assertLanes(name, case.getJSONArray("expected"), LaneOcclusion.apply(lanes(case.getJSONArray("lanes")), boxes))
        }
    }

    /** {"c": [c0, c1, c2], "y": [y_min, y_max]} */
    private fun curveOf(o: JSONObject): LaneCurve {
        val c = o.getJSONArray("c")
        val y = o.getJSONArray("y")
        return LaneCurve(c.getDouble(0), c.getDouble(1), c.getDouble(2), y.getDouble(0), y.getDouble(1))
    }

    @Test
    fun decoderFixturesIncludeTheWindowCases() {
        val cases = fx.getJSONArray("decoder")
        val windows = (0 until cases.length()).map { cases.getJSONObject(it).optInt("window", 1) }.toSet()
        assertEquals(setOf(1, 2, 3), windows)
    }

    @Test
    fun hudSmootherMatchesFixtures() {
        val cases = fx.getJSONArray("hud_smoother")
        assertTrue(cases.length() >= 6)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val p = case.getJSONObject("params")
            val s = LaneHudSmoother(
                minCutoffHz = p.getDouble("min_cutoff_hz"),
                beta = p.getDouble("beta"),
                dCutoffHz = p.getDouble("d_cutoff_hz"),
                resetPx = p.getDouble("reset_px"),
                dropMs = p.getLong("drop_ms"),
                yRefFrac = p.getDouble("y_ref_frac"),
            )
            val ctx = case.getJSONObject("context")
            val steps = case.getJSONArray("steps")
            val expected = case.getJSONArray("expected")
            assertEquals("$name: steps vs expected", steps.length(), expected.length())
            for (i in 0 until steps.length()) {
                val st = steps.getJSONObject(i)
                val out = s.smooth(
                    lanes(st.getJSONArray("lanes")), st.getLong("t_ms"), ctx.getDouble("image_w").toFloat(),
                    ctx.getDouble("crop_top").toFloat(), ctx.getDouble("crop_h").toFloat(),
                )
                assertLanes("$name step $i", expected.getJSONArray(i), out)
            }
        }
    }

    private fun floats(a: JSONArray): List<Float> = (0 until a.length()).map { a.getDouble(it).toFloat() }

    @Test
    fun vanishingPointMatchesFixtures() {
        val cases = fx.getJSONArray("vp")
        assertTrue(cases.length() >= 6)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val p = case.getJSONObject("params")
            val est = VanishingPoint(
                p.getInt("image_w"), p.getInt("image_h"), p.getDouble("fallback_horizon_frac").toFloat(), p.getInt("window"),
            )
            val steps = case.getJSONArray("steps")
            val expected = case.getJSONArray("expected")
            assertEquals("$name: steps vs expected", steps.length(), expected.length())
            for (i in 0 until steps.length()) {
                val st = steps.getJSONObject(i)
                if (st.has("fixed")) {
                    val f = floats(st.getJSONArray("fixed"))
                    est.setFixed(f[0], f[1])
                } else {
                    val l = if (st.isNull("left")) null else pts(st.getJSONArray("left"))
                    val r = if (st.isNull("right")) null else pts(st.getJSONArray("right"))
                    repeat(st.optInt("repeat", 1)) { est.update(l, r) }
                }
                val e = expected.getJSONObject(i)
                val vp = est.vp()
                val ev = e.getJSONArray("vp")
                assertEquals("$name step $i: vp.x", ev.getDouble(0), vp.x.toDouble(), tol)
                assertEquals("$name step $i: vp.y", ev.getDouble(1), vp.y.toDouble(), tol)
                assertEquals("$name step $i: count", e.getInt("count"), est.count())
                val mad = est.mad()
                if (e.isNull("mad")) {
                    assertNull("$name step $i: mad", mad)
                } else {
                    assertNotNull("$name step $i: mad", mad)
                    assertEquals("$name step $i: mad.x", e.getJSONArray("mad").getDouble(0), mad!!.x.toDouble(), tol)
                    assertEquals("$name step $i: mad.y", e.getJSONArray("mad").getDouble(1), mad.y.toDouble(), tol)
                }
            }
        }
    }

    private fun virtualLaneOf(o: JSONObject, vp: VpPoint): VirtualLane {
        val w = o.getInt("image_w")
        val h = o.getInt("image_h")
        return if (o.getString("kind") == "calibration") {
            VirtualLane.fromCalibration(vp, o.getDouble("xl").toFloat(), o.getDouble("xr").toFloat(), w, h)
        } else {
            VirtualLane.fromGeometry(
                vp, w, h, o.getDouble("car_width_m").toFloat(), o.getDouble("cam_h").toFloat(), o.getDouble("fy").toFloat(),
            )
        }
    }

    @Test
    fun virtualLaneMatchesFixtures() {
        val cases = fx.getJSONArray("virtual_lane")
        assertTrue(cases.length() >= 3)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val vpA = floats(case.getJSONArray("vp"))
            val v = virtualLaneOf(case, VpPoint(vpA[0], vpA[1]))
            val (l, r) = v.lines(case.getDouble("step_px").toFloat())
            assertLanes("$name left", JSONArray().put(case.getJSONArray("left")), listOf(l))
            assertLanes("$name right", JSONArray().put(case.getJSONArray("right")), listOf(r))
            val ws = case.getJSONArray("width_at")
            for (i in 0 until ws.length()) {
                val q = ws.getJSONArray(i)
                assertEquals("$name: width_at(${q.getDouble(0)})", q.getDouble(1), v.widthAt(q.getDouble(0).toFloat()).toDouble(), tol)
            }
        }
    }

    @Test
    fun plausibilityMatchesFixtures() {
        val cases = fx.getJSONArray("plausibility")
        assertTrue(cases.length() >= 10)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val ctx = case.getJSONObject("context")
            val vpA = floats(case.getJSONArray("vp"))
            val vp = VpPoint(vpA[0], vpA[1])
            val vo = JSONObject(case.getJSONObject("virtual").toString())
            vo.put("image_w", ctx.getInt("image_w")).put("image_h", ctx.getInt("image_h"))
            val p = case.optJSONObject("params") ?: JSONObject()
            val lp = LanePlausibility(
                tolVpPx = p.optDouble("tol_vp_px", LanePlausibility.TOL_VP_PX.toDouble()).toFloat(),
                minWidthRatio = p.optDouble("min_width_ratio", LanePlausibility.MIN_WIDTH_RATIO.toDouble()).toFloat(),
                maxWidthRatio = p.optDouble("max_width_ratio", LanePlausibility.MAX_WIDTH_RATIO.toDouble()).toFloat(),
                tolJPx = p.optDouble("tol_j_px", LanePlausibility.TOL_J_PX.toDouble()).toFloat(),
            )
            val lead = if (case.isNull("lead")) null else floats(case.getJSONArray("lead")).let { b -> OcclusionBox(b[0], b[1], b[2], b[3], 1f, "car") }
            val out = lp.apply(lanes(case.getJSONArray("lanes")), vp, virtualLaneOf(vo, vp), lead)
            assertLanes(name, case.getJSONArray("expected"), out.lanes)
            val want = case.getJSONObject("reasons")
            for (k in LanePlausibility.REASONS) {
                assertEquals("$name: reason $k", want.optInt(k, 0), out.reasons.getValue(k))
            }
        }
    }

    @Test
    fun interpolatorMatchesFixtures() {
        val cases = fx.getJSONArray("interpolator")
        assertTrue(cases.length() >= 3)
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val name = case.getString("name")
            val ip = LaneInterpolator(case.getDouble("match_px").toFloat())
            val pushes = case.getJSONArray("pushes")
            for (i in 0 until pushes.length()) {
                val pu = pushes.getJSONObject(i)
                ip.push(lanes(pu.getJSONArray("lanes")), pu.getLong("t_ms"))
            }
            val queries = case.getJSONArray("queries")
            for (i in 0 until queries.length()) {
                val q = queries.getJSONObject(i)
                assertLanes("$name query $i", q.getJSONArray("expected"), ip.at(q.getLong("t_ms")))
            }
        }
    }
}
