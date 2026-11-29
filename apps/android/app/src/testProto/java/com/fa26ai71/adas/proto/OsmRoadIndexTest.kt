package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.random.Random

/** amendment 59 (S12): map matching rules of osm_divided.py on synthetic roads (local ENU metres, origin lat0 / lon0). */
class OsmRoadIndexTest {
    private val lat0 = 10.5
    private val lon0 = 107.0

    private fun way(id: Long, flags: Int, vararg xy: Float) = OsmRoadIndex.Way(id, flags, xy)

    private fun lat(y: Double) = lat0 + y / OsmRoadIndex.M_PER_DEG
    private fun lon(x: Double) = lon0 + x / (OsmRoadIndex.M_PER_DEG * cos(lat0 * PI / 180.0))

    /** Dual carriageway: way 1 north-bound at x = 0, way 2 south-bound at x = 20 (listed north to south), a two-way road 3 at x = -300, a lone oneway 4 at x = 1000. */
    private fun network() = OsmRoadIndex(
        listOf(
            way(1, OsmRoadIndex.F_ONEWAY, 0f, -500f, 0f, 0f, 0f, 500f),
            way(2, OsmRoadIndex.F_ONEWAY, 20f, 500f, 20f, 0f, 20f, -500f),
            way(3, 0, -300f, -500f, -300f, 500f),
            way(4, OsmRoadIndex.F_ONEWAY, 1000f, -500f, 1000f, 500f),
            way(5, OsmRoadIndex.F_REVERSE, 2000f, 500f, 2000f, -500f),       // oneway=-1: drawn north to south, driven south to north
            way(6, OsmRoadIndex.F_REVERSE, 2060f, -500f, 2060f, 500f),       // oneway=-1: driven north to south, the opposite carriageway of 5 but 60 m away
        ),
        lat0, lon0,
    )

    private fun at(idx: OsmRoadIndex, x: Double, y: Double, brg: Double?, spd: Double? = 10.0) = idx.match(lat(y), lon(x), brg, spd)

    @Test
    fun dividedCarriagewaysBothDirections() {
        val idx = network()
        val a = at(idx, 2.0, 0.0, 0.0)
        assertEquals(1L, a.wayId); assertTrue(a.divided); assertEquals(2.0, a.distM, 0.01); assertEquals(0.0, a.headingDiffDeg, 0.1)
        val b = at(idx, 19.0, 10.0, 180.0)
        assertEquals(2L, b.wayId); assertTrue(b.divided)
    }

    @Test
    fun twoWayRoadIsNotDividedAndMatchesBothDirections() {
        val idx = network()
        for (brg in listOf(0.0, 180.0, 10.0, 170.0)) {
            val r = at(idx, -297.0, 100.0, brg)
            assertEquals("bearing $brg", 3L, r.wayId); assertFalse(r.divided)
        }
    }

    @Test
    fun wrongDirectionOnAOnewayIsNoMatch() {
        val idx = network()
        // heading south at x = 2: way 1 is north-bound (diff 180), the south-bound way 2 is 18 m away (> 15 m)
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, 180.0))
        // heading east across the road: 90 deg to both
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, 90.0))
        // 29 deg is accepted, 31 deg is not
        assertEquals(1L, at(idx, 2.0, 0.0, 29.0).wayId)
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, 31.0))
    }

    @Test
    fun distanceLimitIs15m() {
        val idx = network()
        assertEquals(1L, at(idx, -14.9, 0.0, 0.0).wayId)
        assertEquals(RoadMatch.NONE, at(idx, -15.1, 0.0, 0.0))
    }

    @Test
    fun loneOnewayOrFarOppositeCarriagewayIsNotDivided() {
        val idx = network()
        val r = at(idx, 1000.0, 0.0, 0.0)
        assertEquals(4L, r.wayId); assertFalse(r.divided)
        // oneway=-1 pair 60 m apart, opposite directions: not within 40 m
        assertFalse(at(idx, 2000.0, 0.0, 0.0).divided)
        assertEquals(5L, at(idx, 2000.0, 0.0, 0.0).wayId)
        assertEquals(RoadMatch.NONE, at(idx, 2000.0, 0.0, 180.0))        // reversed oneway: driving south is wrong way
    }

    @Test
    fun oppositeCarriagewayBeyond40mIsNotDivided() {
        val far = OsmRoadIndex(
            listOf(way(1, OsmRoadIndex.F_ONEWAY, 0f, -500f, 0f, 500f), way(2, OsmRoadIndex.F_ONEWAY, 41f, 500f, 41f, -500f)), lat0, lon0,
        )
        assertFalse(at(far, 0.0, 0.0, 0.0).divided)
        val near = OsmRoadIndex(
            listOf(way(1, OsmRoadIndex.F_ONEWAY, 0f, -500f, 0f, 500f), way(2, OsmRoadIndex.F_ONEWAY, 39f, 500f, 39f, -500f)), lat0, lon0,
        )
        assertTrue(at(near, 0.0, 0.0, 0.0).divided)
    }

    @Test
    fun dualCarriagewayTagWithAParallelOnewayIsDivided() {
        val idx = OsmRoadIndex(
            listOf(way(1, OsmRoadIndex.F_DUAL, 0f, -500f, 0f, 500f), way(2, OsmRoadIndex.F_ONEWAY, 25f, 500f, 25f, -500f)), lat0, lon0,
        )
        // dual two-way way: the matched direction follows the GPS bearing, so a north-bound fix sees the south-bound oneway as opposite
        assertTrue(at(idx, 1.0, 0.0, 0.0).divided)
        assertFalse(at(idx, 1.0, 0.0, 180.0).divided)    // heading south: the south-bound oneway is the SAME direction
        // a parallel oneway in the SAME direction is not opposite
        val same = OsmRoadIndex(
            listOf(way(1, OsmRoadIndex.F_DUAL, 0f, -500f, 0f, 500f), way(2, OsmRoadIndex.F_ONEWAY, 25f, -500f, 25f, 500f)), lat0, lon0,
        )
        assertFalse(at(same, 1.0, 0.0, 0.0).divided)
        assertTrue(at(same, 1.0, 0.0, 180.0).divided)      // heading south on the dual way: the north-bound oneway is opposite
    }

    @Test
    fun missingBearingOrLowSpeedKeepsThePreviousMatch() {
        val idx = network()
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, null))             // nothing to keep yet
        val first = at(idx, 2.0, 0.0, 0.0)
        assertEquals(1L, first.wayId)
        assertEquals(first, at(idx, 500.0, 0.0, null))                    // bearing missing
        assertEquals(first, at(idx, 500.0, 0.0, 0.0, spd = 1.9))          // speed below 2 m/s
        assertEquals(first, at(idx, 500.0, 0.0, 0.0, spd = null))
        assertEquals(first, at(idx, 500.0, 0.0, Double.NaN))
        assertEquals(1L, at(idx, 2.0, 100.0, 0.0, spd = 2.0).wayId)       // 2 m/s is enough
        // a fix with no matching way forgets the previous match
        assertEquals(RoadMatch.NONE, at(idx, 500.0, 0.0, 0.0))
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, null))
        idx.match(lat(0.0), lon(2.0), 0.0, 10.0)
        idx.reset()
        assertEquals(RoadMatch.NONE, at(idx, 2.0, 0.0, null))
    }

    @Test
    fun noisyGpsOnADualCarriagewayStaysDivided() {
        val idx = network()
        val rnd = Random(7)
        var matched = 0; var divided = 0
        for (i in 0 until 400) {
            val north = i % 2 == 0
            val x = (if (north) 0.0 else 20.0) + rnd.nextDouble(-8.0, 8.0)     // up to 8 m lateral GPS error, still within 15 m of its own way
            val y = rnd.nextDouble(-400.0, 400.0)
            val brg = (if (north) 0.0 else 180.0) + rnd.nextDouble(-15.0, 15.0)
            val r = at(idx, x, y, (brg + 360.0) % 360.0)
            if (r.wayId == (if (north) 1L else 2L)) matched++
            if (r.divided) divided++
        }
        // 8 m noise on a 20 m spacing: the nearer way can be the opposite one only with the wrong heading, which is rejected
        assertEquals(400, matched)
        assertEquals(400, divided)
    }

    @Test
    fun noisyGpsOnATwoWayRoadIsNeverDivided() {
        val idx = network()
        val rnd = Random(11)
        for (i in 0 until 200) {
            val r = at(idx, -300.0 + rnd.nextDouble(-10.0, 10.0), rnd.nextDouble(-400.0, 400.0), (if (i % 2 == 0) 0.0 else 180.0) + rnd.nextDouble(-20.0, 20.0))
            assertEquals(3L, r.wayId)
            assertFalse(r.divided)
        }
    }

    @Test
    fun timelineTakesTheNearestFixAndSkipsFixesWithoutPosition() {
        val idx = network()
        val fixes = listOf(
            RoadFix(0.0, lat(0.0), lon(2.0), 0.0, 10.0),                 // way 1 divided
            RoadFix(1000.0, lat(0.0), lon(-297.0), 0.0, 10.0),           // way 3
            RoadFix(1500.0, Double.NaN, lon(2.0), 0.0, 10.0),            // no position: skipped
            RoadFix(2000.0, 0.0, 0.0, 0.0, 10.0),                        // lat = lon = 0: skipped
        )
        val tl = OsmRoadIndex.matchAll(idx, fixes)
        assertEquals(2, tl.size)
        assertEquals(1L, tl.at(-5000.0)!!.wayId)
        assertEquals(1L, tl.at(499.0)!!.wayId)
        assertEquals(3L, tl.at(501.0)!!.wayId)
        assertEquals(3L, tl.at(99999.0)!!.wayId)
        assertEquals(null, RoadTimeline(DoubleArray(0), emptyList()).at(1.0))
    }

    @Test
    fun assetLoaderChecksTheHeader() {
        val bin = javaClass.classLoader!!.getResourceAsStream("s12parity/osm_subset.bin")!!.readBytes()
        val header = javaClass.classLoader!!.getResourceAsStream("s12parity/osm_subset.json")!!.bufferedReader().use { it.readText() }
        val idx = OsmRoadIndex.load(bin, header)
        assertTrue(idx.wayCount > 100)
        assertTrue(idx.segmentCount > idx.wayCount)
        val bad = bin.copyOf().also { it[bin.size / 2] = (it[bin.size / 2] + 1).toByte() }
        try { OsmRoadIndex.load(bad, header); fail("sha256 mismatch accepted") } catch (_: IllegalArgumentException) {}
        try { OsmRoadIndex.load(bin.copyOf(bin.size - 1), header); fail("short asset accepted") } catch (_: IllegalArgumentException) {}
    }
}
