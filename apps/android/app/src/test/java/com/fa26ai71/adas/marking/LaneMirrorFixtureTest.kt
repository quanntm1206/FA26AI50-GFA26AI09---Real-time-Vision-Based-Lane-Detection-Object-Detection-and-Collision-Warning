package com.fa26ai71.adas.marking

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Shared fixtures of the Python mirrors (scripts/phone/lane_mirror.py, checked by tests/phone/test_lane_mirror.py) against the
 * Kotlin classes UfldV2Decoder, LaneSmoother and LaneInterpolator: same input, same output within the fixture tolerance (0.5 px).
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
            val out = UfldV2Decoder.decode(logits, lanes = lanes, rows = rows, grid = grid, minPoints = case.getInt("min_points"))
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
