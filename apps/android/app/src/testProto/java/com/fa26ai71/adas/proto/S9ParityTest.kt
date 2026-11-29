package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.zip.GZIPInputStream

/**
 * amendment 49: S9Gate vs the Python mirror (scripts/phone/warn_rules_replay.py S9) on one real A73 log. Fixture from
 * scripts/phone/s9_parity_fixture.py: the REF mirror rows (levels before S9), the ego speed and the onsets Python blocked.
 * Replay: per video_ms frame observe every row (X = ((x1 + x2) / 2 - cx) * H / (y2 - v0), unknown when y2 <= v0 + 2), then for every lead
 * row that is an onset (previous lead row of the track at level 0, a blocked onset counts as 0) ask blockOnset with the row's ego speed.
 */
class S9ParityTest {
    private class Row(
        val vm: Long, val id: Int?, val range: Double?, val x1: Double, val x2: Double, val y2: Double,
        val lead: Boolean, val level: Int, val ego: Double?,
    )

    private fun res(name: String) = javaClass.classLoader!!.getResourceAsStream("s9parity/$name") ?: error("missing resource s9parity/$name")

    private fun dbl(s: String): Double? = if (s.isEmpty()) null else s.toDouble().takeIf { !it.isNaN() }

    private fun meta(): Map<String, Double> {
        val text = res("meta.json").bufferedReader().use { it.readText() }
        return Regex("\"(cx|v0|H|m|hw)\":\\s*([-0-9.eE]+)").findAll(text).associate { it.groupValues[1] to it.groupValues[2].toDouble() }
    }

    private fun rows(): List<Row> = GZIPInputStream(res("s9_parity_rows.csv.gz")).bufferedReader().useLines { lines ->
        val it = lines.iterator()
        assertEquals("video_ms,track_id,range_m,x1,x2,y2,is_lead,level,ego_mps", it.next())
        val out = ArrayList<Row>()
        while (it.hasNext()) {
            val c = it.next().split(',')
            out.add(Row(c[0].toDouble().toLong(), dbl(c[1])?.toInt(), dbl(c[2]), c[3].toDouble(), c[4].toDouble(), c[5].toDouble(),
                c[6].toInt() == 1, c[7].toInt(), dbl(c[8])))
        }
        out
    }

    @Test
    fun blocksTheSameOnsetsAsPython() {
        val meta = meta()
        val cx = meta.getValue("cx"); val v0 = meta.getValue("v0"); val hh = meta.getValue("H")
        val expected = res("s9_parity_expected.csv").bufferedReader().useLines { ls ->
            ls.drop(1).filter { it.isNotBlank() }.map { l -> l.split(',').let { it[0].toLong() to it[1].toInt() } }.toSet()
        }
        val all = rows()
        val gate = S9Gate(m = meta.getValue("m"), hw = meta.getValue("hw"))
        val prev = HashMap<Int, Int>()
        val blocked = LinkedHashSet<Pair<Long, Int>>()
        var onsets = 0
        var i = 0
        while (i < all.size) {
            var j = i
            while (j < all.size && all[j].vm == all[i].vm) j++       // frames are consecutive video_ms groups in file order
            val t = all[i].vm / 1000.0
            for (k in i until j) {
                val r = all[k]
                val id = r.id ?: continue
                val dy = r.y2 - v0
                val x = if (dy > 2) ((r.x1 + r.x2) / 2 - cx) * hh / dy else null
                gate.observe(id, t, r.range, x)
            }
            for (k in i until j) {
                val r = all[k]
                val id = r.id ?: continue
                if (!r.lead) continue
                var lv = r.level
                if (lv >= 1 && (prev[id] ?: 0) == 0) {
                    onsets++
                    if (gate.blockOnset(id, t, r.ego)) { blocked.add(r.vm to id); lv = 0 }
                }
                prev[id] = lv
            }
            i = j
        }
        println("S9 parity: rows=${all.size} onsets=$onsets expected blocks=${expected.size} Kotlin blocks=${blocked.size}")
        assertTrue("fixture has no expected block", expected.isNotEmpty())
        assertEquals("missing: ${expected - blocked}, extra: ${blocked - expected}", expected, blocked)
    }
}
