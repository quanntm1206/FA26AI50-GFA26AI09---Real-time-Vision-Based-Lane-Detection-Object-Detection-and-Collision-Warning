package com.fa26ai71.adas.marking

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Kotlin port == Python reference, on goldens written by scripts/lane/phone_marking_export.py (ed_phone_marking_20261003). */
class MarkingCoreTest {
    private fun res(name: String): ByteArray = javaClass.classLoader!!.getResourceAsStream("marking/$name")!!.readBytes()
    private fun json(name: String) = JSONObject(String(res(name)))

    private fun grid(a: JSONArray): Array<DoubleArray> =
        Array(a.length()) { r -> val row = a.getJSONArray(r); DoubleArray(row.length()) { c -> if (row.isNull(c)) Double.NaN else row.getDouble(c) } }

    private fun boolGrid(a: JSONArray): Array<BooleanArray> =
        Array(a.length()) { r -> val row = a.getJSONArray(r); BooleanArray(row.length()) { c -> row.getInt(c) != 0 } }

    private fun str(o: JSONObject, k: String): String? = if (o.isNull(k)) null else o.getString(k)

    @Test
    fun colourConversionMatchesOpenCv() {
        val g = json("golden_colour.json")
        val bgr = g.getJSONArray("bgr")
        var hMiss = 0
        for (i in 0 until bgr.length()) {
            val p = bgr.getJSONArray(i)
            val b = p.getInt(0); val gg = p.getInt(1); val r = p.getInt(2)
            assertEquals("gray $i", g.getJSONArray("gray").getInt(i), ColorConv.gray(r, gg, b))
            val (h, s) = ColorConv.hs(r, gg, b)
            assertEquals("s $i", g.getJSONArray("s").getInt(i), s)
            if (h != g.getJSONArray("h").getInt(i)) hMiss++
        }
        assertEquals("hue mismatches", 0, hMiss)
    }

    @Test
    fun egoGeometryAndStripMatchPython() {
        val g = json("golden_geometry.json")
        val W = g.getInt("width"); val H = g.getInt("height")
        val lanes = g.getJSONArray("lanes").let { a ->
            List(a.length()) { i ->
                val pts = a.getJSONArray(i)
                Polyline(DoubleArray(pts.length()) { pts.getJSONArray(it).getDouble(0) }, DoubleArray(pts.length()) { pts.getJSONArray(it).getDouble(1) })
            }
        }
        val geo = MarkingCore.egoGeometry(lanes, W, H)
        assertNotNull(geo); geo!!
        assertEquals(g.getInt("left_index"), geo.left); assertEquals(g.getInt("right_index"), geo.right)
        assertEquals(g.getDouble("y_vp"), geo.yVp, 1e-6); assertEquals(g.getDouble("h"), geo.h, 1e-9)
        val gray = res("golden_geometry_gray.u8").map { it.toInt() and 0xff }.toIntArray()
        val yel = res("golden_geometry_yellow.u8").map { it.toInt() != 0 }.toBooleanArray()
        for ((side, idx) in listOf("left" to geo.left, "right" to geo.right)) {
            val s = MarkingCore.sampleStrip(gray, yel, W, H, lanes[idx], geo.yVp, geo.h, g.getDouble("f"))
            val exp = g.getJSONObject("strips").getJSONObject(side)
            val eg = grid(exp.getJSONArray("gray")); val ey = boolGrid(exp.getJSONArray("yellow"))
            var cells = 0
            for (r in 0 until MarkingConst.ROWS) for (c in 0 until MarkingConst.COLS) {
                if (eg[r][c].isNaN()) assertTrue("$side nan $r,$c", s.gray[r][c].isNaN()) else { assertEquals("$side $r,$c", eg[r][c], s.gray[r][c], 0.0); cells++ }
                assertEquals("$side yellow $r,$c", ey[r][c], s.yellow[r][c])
            }
            assertTrue(cells > 1000)
            assertEquals(exp.getJSONArray("xobs").getDouble(1), s.xMax, 1e-9)
        }
    }

    @Test
    fun normaliseC4AndDecisionMatchPython() {
        val g = json("golden_marking.json")
        val tau = g.getDouble("tau")
        val samples = g.getJSONArray("samples")
        for (i in 0 until samples.length()) {
            val s = samples.getJSONObject(i)
            val gray = grid(s.getJSONArray("gray")); val yl = boolGrid(s.getJSONArray("yellow"))
            val xMax = s.getDouble("x_max")
            val x = MarkingCore.normalise(gray, xMax)
            val ch0 = x.copyOfRange(0, MarkingConst.ROWS * MarkingConst.COLS)
            // float32 sums: numpy pairwise vs sequential order differ by ~1e-6 relative
            val sum = x.sumOf { it.toDouble() }; val absSum = x.sumOf { kotlin.math.abs(it).toDouble() }
            assertEquals("sum $i", s.getDouble("normalised_sum"), sum, 1e-5 * maxOf(1.0, kotlin.math.abs(sum)))
            assertEquals("abs sum $i", s.getDouble("normalised_abs_sum"), absSum, 1e-5 * maxOf(1.0, absSum))
            val row50 = s.getJSONArray("normalised_row50")
            for (c in 0 until MarkingConst.COLS) assertEquals("row50 $i/$c", row50.getDouble(c), x[50 * MarkingConst.COLS + c].toDouble(), 1e-4)
            val (c4, frac) = MarkingCore.decideAndPaint(gray, yl, xMax, C4Params.FROZEN)
            val ec4 = s.getJSONObject("c4")
            assertEquals("c4 type $i", str(ec4, "type"), c4.type); assertEquals("c4 reason $i", str(ec4, "reason"), c4.reason)
            if (c4.type != null) { assertEquals("mult $i", str(ec4, "multiplicity"), c4.multiplicity); assertEquals("color $i", str(ec4, "color"), c4.color) }
            if (s.isNull("paint_fraction")) assertEquals(null, frac) else assertEquals("frac $i", s.getDouble("paint_fraction"), frac!!, 1e-12)
            val pj = s.getJSONArray("probs")
            val d = MarkingCore.frameDecision(FloatArray(pj.length()) { pj.getDouble(it).toFloat() }, c4, tau)
            val ed = s.getJSONObject("decision")
            assertEquals("decision type $i", str(ed, "type"), d.type)
            if (d.type != null) { assertEquals("decision mult $i", str(ed, "multiplicity"), d.multiplicity); assertEquals("decision color $i", str(ed, "color"), d.color) }
        }
    }

    @Test
    fun voterMatchesPythonVoteRule() {
        val v = Voter()
        val solid = MarkDecision("solid", "single", "white", null, 0.9)
        val broken = MarkDecision("broken", "single", "white", null, 0.8)
        assertEquals("solid", v.push(solid).type)
        assertEquals("TYPE_CONFLICT", v.push(broken).reason)
        assertEquals("broken", v.push(broken).type)
        assertEquals("broken", v.push(MarkDecision(null, null, null, "LOW_CONFIDENCE", 0.3)).type)
    }
}

class MarkingArgbTest {
    @Test
    fun argbSamplerEqualsPlaneSampler() {
        val W = 64; val H = 48
        val argb = IntArray(W * H) { i -> val x = i % W; val y = i / W; (0xff shl 24) or (((x * 13 + y * 2) % 256) shl 16) or (((x * 5 + y * 11) % 256) shl 8) or ((x * 7 + y * 3) % 256) }
        val (gray, yel) = ColorConv.planes(argb)
        val p = Polyline(doubleArrayOf(30.0, 20.0, 5.0), doubleArrayOf(20.0, 30.0, 47.0))
        val a = MarkingCore.sampleStrip(gray, yel, W, H, p, 10.0, 1.5, 40.0)
        val b = MarkingCore.sampleStripArgb(argb, W, H, p, 10.0, 1.5, 40.0)
        for (r in 0 until MarkingConst.ROWS) for (c in 0 until MarkingConst.COLS) {
            if (a.gray[r][c].isNaN()) assertTrue(b.gray[r][c].isNaN()) else assertEquals(a.gray[r][c], b.gray[r][c], 0.0)
            assertEquals(a.yellow[r][c], b.yellow[r][c])
        }
    }
}
