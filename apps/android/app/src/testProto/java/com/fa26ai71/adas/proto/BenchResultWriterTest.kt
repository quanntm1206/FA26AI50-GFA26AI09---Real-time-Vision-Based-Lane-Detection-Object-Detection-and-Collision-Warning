package com.fa26ai71.adas.proto

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.Rule
import java.io.File

class BenchResultWriterTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun documentHasSchemaKeys() {
        val header = JSONObject()
        for (k in BenchResultWriter.HEADER_KEYS) {
            when (k) {
                "models" -> header.put(k, JSONArray())
                "device_model", "app_version", "ort_version" -> header.put(k, "x")
                else -> header.put(k, 1)
            }
        }
        val items = JSONArray().put(
            JSONObject()
                .put("id", "b1")
                .put("file", "img/b1.jpg")
                .put("tasks", JSONArray().put("object"))
                .put("timestamp_ms", 1L)
                .put("thermal_status", 0)
                .put("battery_temp_c", 30.0)
                .put("paused_s", 0.0),
        )
        val doc = BenchResultWriter.buildDocument("bdd_val", header, items)
        assertEquals("bdd_val", doc.getString("set"))
        val h = doc.getJSONObject("header")
        for (k in BenchResultWriter.HEADER_KEYS) {
            assertTrue("missing header.$k", h.has(k))
        }
        val item = doc.getJSONArray("items").getJSONObject(0)
        for (k in BenchResultWriter.ITEM_KEYS) {
            assertTrue("missing item.$k", item.has(k))
        }
    }

    @Test
    fun writesAtomicallyViaTempThenRename() {
        val dir = tmp.newFolder("bench_out")
        val target = File(dir, "results.json")
        BenchResultWriter.writeAtomic(target, "{\"ok\":true}")
        assertTrue(target.isFile)
        assertEquals("{\"ok\":true}", target.readText())
        assertFalse(File(dir, "results.json.tmp").exists())

        BenchResultWriter.writeAtomic(target, "{\"ok\":false,\"n\":2}")
        assertEquals("{\"ok\":false,\"n\":2}", target.readText())

        BenchResultWriter.writeProgress(dir, 3, 10)
        assertEquals("done 3/10\n", File(dir, "progress.txt").readText())
        BenchResultWriter.writeDoneMarker(dir)
        assertTrue(File(dir, "DONE").isFile)
    }
}
