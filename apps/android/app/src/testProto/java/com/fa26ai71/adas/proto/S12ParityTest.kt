package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.zip.GZIPInputStream

/**
 * amendment 59: S12 (OsmRoadIndex + S12Gate) vs the Python reference (osm_divided.py + warn_rules_replay.py S12, m = 2) on the 11 real group-T runs
 * of the LOSO pre-registration. Fixture from scripts/phone/s12_parity_fixture.py. Three checks:
 *  1. map matching: every GPS fix, Kotlin way id / divided flag vs Python `match_fixes`;
 *  2. the gate alone, with the divided flag Python read from road.csv;
 *  3. end to end: the Kotlin road timeline (nearest fix) + gate. The onset decision is every lead row that starts a warning
 *     (previous lead row of the track at level 0, a blocked onset counts as 0); parity = decisions where Kotlin and Python agree (block / keep).
 */
class S12ParityTest {
    private class Row(
        val seg: String, val vm: Long, val id: Int?, val range: Double?, val x1: Double, val x2: Double, val y2: Double,
        val lead: Boolean, val level: Int, val ego: Double?, val divided: Boolean,
    )

    private class Gps(val seg: String, val vm: Double, val lat: Double, val lon: Double, val speed: Double?, val bearing: Double?, val way: Long, val divided: Boolean)

    private fun res(name: String) = javaClass.classLoader!!.getResourceAsStream("s12parity/$name") ?: error("missing resource s12parity/$name")

    private fun dbl(s: String): Double? = if (s.isEmpty()) null else s.toDouble().takeIf { !it.isNaN() }

    private data class SegCal(val cx: Double, val v0: Double, val h: Double)

    private fun meta(): Pair<Double, Map<String, SegCal>> {
        val text = res("meta.json").bufferedReader().use { it.readText() }
        val j = org.json.JSONObject(text)
        val segs = j.getJSONObject("segments")
        return j.getDouble("m") to segs.keys().asSequence().associateWith { k ->
            segs.getJSONObject(k).let { SegCal(it.getDouble("cx"), it.getDouble("v0"), it.getDouble("H")) }
        }
    }

    private fun rows(): List<Row> = GZIPInputStream(res("s12_parity_rows.csv.gz")).bufferedReader().useLines { lines ->
        val it = lines.iterator()
        assertEquals("seg,video_ms,track_id,range_m,x1,x2,y2,is_lead,level,ego_mps,divided", it.next())
        val out = ArrayList<Row>()
        while (it.hasNext()) {
            val c = it.next().split(',')
            out.add(Row(c[0], c[1].toDouble().toLong(), dbl(c[2])?.toInt(), dbl(c[3]), c[4].toDouble(), c[5].toDouble(), c[6].toDouble(),
                c[7].toInt() == 1, c[8].toInt(), dbl(c[9]), c[10].toInt() == 1))
        }
        out
    }

    // s12_gps.csv.gz is the GPS track of the test drive and is left out of released archives: skip, do not fail, without it.
    private fun gpsStream(): java.io.InputStream {
        val s = javaClass.classLoader!!.getResourceAsStream("s12parity/s12_gps.csv.gz")
        org.junit.Assume.assumeTrue("s12parity/s12_gps.csv.gz withheld (GPS of the drive)", s != null)
        return s!!
    }

    private fun gps(): List<Gps> = GZIPInputStream(gpsStream()).bufferedReader().useLines { lines ->
        val it = lines.iterator()
        assertEquals("seg,video_ms,lat,lon,speed_mps,bearing_deg,way_id,divided", it.next())
        val out = ArrayList<Gps>()
        while (it.hasNext()) {
            val c = it.next().split(',')
            out.add(Gps(c[0], c[1].toDouble(), c[2].toDouble(), c[3].toDouble(), dbl(c[4]), dbl(c[5]), c[6].toLong(), c[7].toInt() == 1))
        }
        out
    }

    private fun expected(): Set<Triple<String, Long, Int>> = res("s12_parity_expected.csv").bufferedReader().useLines { ls ->
        ls.drop(1).filter { it.isNotBlank() }.map { l -> l.split(',').let { Triple(it[0], it[1].toLong(), it[2].toInt()) } }.toSet()
    }

    private fun index(): OsmRoadIndex = OsmRoadIndex.load(res("osm_subset.bin").readBytes(), res("osm_subset.json").bufferedReader().use { it.readText() })

    private class Outcome(val onsets: Int, val blocked: Set<Triple<String, Long, Int>>, val decisions: Map<Triple<String, Long, Int>, Boolean>)

    /** Replay of every segment; [dividedOf] gives the divided flag of a row (Python's, or the Kotlin road timeline's). */
    private fun replay(all: List<Row>, m: Double, cal: Map<String, SegCal>, dividedOf: (Row) -> Boolean): Outcome {
        val blocked = LinkedHashSet<Triple<String, Long, Int>>()
        val decisions = HashMap<Triple<String, Long, Int>, Boolean>()
        var onsets = 0
        var i = 0
        while (i < all.size) {
            val seg = all[i].seg
            var e = i
            while (e < all.size && all[e].seg == seg) e++
            val c = cal.getValue(seg)
            val gate = S12Gate(m = m)
            val prev = HashMap<Int, Int>()
            var a = i
            while (a < e) {
                var b = a
                while (b < e && all[b].vm == all[a].vm) b++       // frames are consecutive video_ms groups in file order
                val t = all[a].vm / 1000.0
                for (k in a until b) {
                    val r = all[k]
                    val id = r.id ?: continue
                    val dy = r.y2 - c.v0
                    gate.observe(id, t, r.range, if (dy > 2) ((r.x1 + r.x2) / 2 - c.cx) * c.h / dy else null)
                }
                for (k in a until b) {
                    val r = all[k]
                    val id = r.id ?: continue
                    if (!r.lead) continue
                    var lv = r.level
                    if (lv >= 1 && (prev[id] ?: 0) == 0) {
                        onsets++
                        val key = Triple(seg, r.vm, id)
                        val block = gate.blockOnset(id, t, r.ego, dividedOf(r))
                        decisions[key] = block
                        if (block) { blocked.add(key); lv = 0 }
                    }
                    prev[id] = lv
                }
                a = b
            }
            i = e
        }
        return Outcome(onsets, blocked, decisions)
    }

    private fun report(name: String, o: Outcome, expected: Set<Triple<String, Long, Int>>): Double {
        val pyOnsets = rowsPyOnsets
        val agree = o.decisions.count { (k, blocked) -> blocked == (k in expected) }
        val parity = 100.0 * agree / maxOf(o.decisions.size, pyOnsets)
        println("S12 parity [$name]: onset decisions=${o.decisions.size} (Python ${pyOnsets}) agree=$agree parity=${"%.2f".format(parity)}% " +
            "expected blocks=${expected.size} Kotlin blocks=${o.blocked.size} missing=${expected - o.blocked} extra=${o.blocked - expected}")
        return parity
    }

    private var rowsPyOnsets = 0

    private fun pyOnsets(): Int = org.json.JSONObject(res("meta.json").bufferedReader().use { it.readText() }).getInt("onsets")

    @Test
    fun gateAloneBlocksTheSameOnsetsAsPython() {
        val (m, cal) = meta()
        rowsPyOnsets = pyOnsets()
        val exp = expected()
        assertTrue("fixture has no expected block", exp.isNotEmpty())
        val o = replay(rows(), m, cal) { it.divided }
        val p = report("gate, Python road", o, exp)
        assertEquals("onset decisions", rowsPyOnsets, o.decisions.size)
        assertEquals("missing: ${exp - o.blocked}, extra: ${o.blocked - exp}", exp, o.blocked)
        assertTrue(p >= 99.0)
    }

    @Test
    fun mapMatchingEqualsPythonPerFix() {
        val idx = index()
        var n = 0; var sameWay = 0; var sameDivided = 0
        val bad = ArrayList<String>()
        for ((seg, fixes) in gps().groupBy { it.seg }) {
            val tl = OsmRoadIndex.matchAll(idx, fixes.map { RoadFix(it.vm, it.lat, it.lon, it.bearing, it.speed) })
            assertEquals(fixes.size, tl.size)
            for (f in fixes) {
                val g = tl.at(f.vm)!!
                n++
                if (g.wayId == f.way) sameWay++ else if (bad.size < 10) bad.add("$seg ${f.vm}: way ${g.wayId} != ${f.way}")
                if (g.divided == f.divided) sameDivided++
            }
        }
        println("S12 map match: fixes=$n same way=$sameWay (${"%.3f".format(100.0 * sameWay / n)}%) same divided=$sameDivided (${"%.3f".format(100.0 * sameDivided / n)}%) $bad")
        assertTrue("way parity ${100.0 * sameWay / n}% $bad", sameWay >= 0.995 * n)
        assertTrue("divided parity ${100.0 * sameDivided / n}%", sameDivided >= 0.995 * n)
    }

    @Test
    fun endToEndKotlinRoadAndGateReproducePython() {
        val (m, cal) = meta()
        rowsPyOnsets = pyOnsets()
        val exp = expected()
        val idx = index()
        val timelines = gps().groupBy { it.seg }.mapValues { (_, f) -> OsmRoadIndex.matchAll(idx, f.map { RoadFix(it.vm, it.lat, it.lon, it.bearing, it.speed) }) }
        val o = replay(rows(), m, cal) { r -> timelines[r.seg]?.at(r.vm.toDouble())?.divided ?: false }
        val p = report("end to end, Kotlin road", o, exp)
        assertTrue("parity $p% (need >= 99)", p >= 99.0)
    }
}
