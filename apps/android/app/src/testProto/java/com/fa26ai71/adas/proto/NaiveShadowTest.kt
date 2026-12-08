package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * amendment 77: [NaiveShadow] reproduces the NAIVE arm of the amendment 74 phone run 20261004_082052_NAIVE (first 2400 lead rows, 26
 * level>=1 rises; golden = the device's own tracks.csv range_m / ttc_s / level, vehicle-type decision from its metrics.csv), the same check
 * the Python mirror passed (control C1, scripts/ext77/control_c1.py).
 */
class NaiveShadowTest {
    private val prior = RangeSizePrior.fromJson(File("src/proto/assets/size_prior_v1.json").readText())
    private val fy = RangeSizePrior.fyForFrameWidth(1920)

    private fun col(h: List<String>, r: List<String>, k: String) = r[h.indexOf(k)]

    @Test
    fun reproducesDeviceNaiveRun() {
        val lines = javaClass.classLoader!!.getResource("ext77_naive_golden.csv")!!.readText().trim().lines()
        val h = lines.first().split(",")
        val ns = NaiveShadow(prior, 1.6)
        var rows = 0
        var rangeRows = 0
        for (line in lines.drop(1)) {
            val r = line.split(",")
            val box = DetBox(col(h, r, "x1").toFloat(), col(h, r, "y1").toFloat(), col(h, r, "x2").toFloat(), col(h, r, "y2").toFloat(),
                1f, 0, col(h, r, "cls"))
            val predicted = col(h, r, "predicted").toDouble().toInt() == 1
            val track = Track(col(h, r, "track_id").toDouble().toInt(), box, 0, 1, predicted = predicted)
            val vt = col(h, r, "vt_label").ifEmpty { null }?.let { it to col(h, r, "vt_conf").toDouble() }
            val out = ns.update(track, runDet = !predicted, tNs = col(h, r, "t_ns").toLong(), fy = fy, imageW = 1920, imageH = 1080,
                vehicleType = vt)!!
            val logRange = col(h, r, "range_m").toDoubleOrNull()
            if (!predicted && logRange != null) {
                assertEquals("range row ${col(h, r, "t_ns")}", logRange, out.rangeM!!, 1e-6)
                rangeRows++
            }
            val logTtc = col(h, r, "ttc_s").toDoubleOrNull()
            // relative tolerance: TTC of a slowly closing far lead reaches 1000+ s, where the csv round trip of the ranges shows at 1e-9
            if (logTtc == null) assertNull("ttc row ${col(h, r, "t_ns")}", out.ttcS)
            else assertEquals(logTtc, out.ttcS!!, 1e-6 * maxOf(1.0, logTtc))
            assertEquals("level row ${col(h, r, "t_ns")}", col(h, r, "level").toInt(), out.level)
            rows++
        }
        assertEquals(2400, rows)
        assertTrue(rangeRows > 1000)
    }

    @Test
    fun noLeadNoOutputAndDisplayLevel() {
        val ns = NaiveShadow(prior, 1.6)
        assertNull(ns.update(null, true, 0L, fy, 1920, 1080, null))
        val n2 = NaiveShadow.Out(10.0, 1.2, 2)
        assertEquals(1, NaiveShadow.displayLevel(1, n2, visual = false))
        assertEquals(2, NaiveShadow.displayLevel(1, n2, visual = true))
        assertEquals(2, NaiveShadow.displayLevel(2, NaiveShadow.Out(null, null, 0), visual = true))
        assertEquals(1, NaiveShadow.displayLevel(1, null, visual = true))
    }

    @Test
    fun twoTierExtra() {
        assertEquals("off", FpsConfig.fromExtras(emptyMap()).twoTier)
        assertEquals("visual", FpsConfig.fromExtras(mapOf("two_tier" to "visual")).twoTier)
        assertEquals("visual", FpsConfig.fromExtras(mapOf("two_tier" to "visual")).toJson().getString("two_tier"))
        assertTrue(runCatching { FpsConfig.fromExtras(mapOf("two_tier" to "audible")) }.isFailure)
    }
}
