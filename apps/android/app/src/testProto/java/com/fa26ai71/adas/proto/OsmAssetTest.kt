package com.fa26ai71.adas.proto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The shipped S12 road table (assets/osm_divided_hcm.bin, tracked since 2026-11-30) loads, matches the sha256 in its tracked
 * header (checked inside [OsmRoadIndex.load]) and has the way / segment counts the header records. Fails when the table is
 * missing, so a fresh clone cannot silently build an APK whose S12 gate never blocks.
 */
class OsmAssetTest {
    private val dir = File("src/proto/assets")

    @Test
    fun shippedRoadTableLoadsAndMatchesHeader() {
        val bin = File(dir, OsmRoadIndex.ASSET_BIN)
        val hdr = File(dir, OsmRoadIndex.ASSET_HEADER)
        assertTrue("missing ${bin.path}", bin.isFile)
        val header = hdr.readText()
        val h = JSONObject(header)
        assertEquals(h.getLong("bytes"), bin.length())
        val idx = OsmRoadIndex.load(bin.readBytes(), header)
        assertEquals(h.getInt("ways"), idx.wayCount)
        assertEquals(h.getInt("segments"), idx.segmentCount)
        assertEquals(h.getDouble("origin_lat"), idx.lat0, 1e-9)
        assertEquals(h.getDouble("origin_lon"), idx.lon0, 1e-9)
    }
}
