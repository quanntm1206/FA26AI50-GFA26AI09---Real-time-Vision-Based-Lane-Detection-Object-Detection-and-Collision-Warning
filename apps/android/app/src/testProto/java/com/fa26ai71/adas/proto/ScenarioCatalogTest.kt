package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.security.MessageDigest

/** The shipped scenarios.json parses, every clip / GPS file exists with its recorded sha256, and each GPS CSV covers its clip. */
class ScenarioCatalogTest {
    private val dir = File("src/proto/assets/${ScenarioCatalog.DIR}")

    private fun sha(f: File): String =
        MessageDigest.getInstance("SHA-256").digest(f.readBytes()).joinToString("") { "%02x".format(it) }

    @Test
    fun shippedScenariosAreCompleteAndGpsCoversEachClip() {
        val list = ScenarioCatalog.parse(File(dir, "scenarios.json").readText())
        assertEquals(10, list.size)
        assertEquals(list.size, list.map { it.id }.toSet().size)
        for (s in list) {
            val clip = File(dir, s.clip)
            val gps = File(dir, s.gps)
            assertTrue("missing ${clip.path}", clip.isFile)
            assertEquals(s.clipSha256, sha(clip))
            assertEquals(s.gpsSha256, sha(gps))
            val csv = GpsCsvSpeed.parse(gps.readText())
            assertTrue("${s.id}: GPS rows ${csv.size}", csv.size >= s.durationS.toInt() / 2)
            // a sample within 1.5 s exists at the start and the end of the clip (GpsCsvSpeed.at tolerance)
            assertTrue("${s.id}: no GPS at clip start", csv.at(500.0) != null)
            assertTrue("${s.id}: no GPS at clip end", csv.at(s.durationS * 1000.0 - 500.0) != null)
        }
    }

    @Test
    fun parseReadsFields() {
        val s = ScenarioCatalog.parse(
            """{"scenarios":[{"id":"01","title":"T","description":"D","clip":"a.mp4","gps":"a_gps.csv","duration_s":40,
               "clip_sha256":"x","gps_sha256":"y"}]}""",
        ).single()
        assertEquals("01  T", s.label)
        assertEquals(40.0, s.durationS, 0.0)
    }
}
