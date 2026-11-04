package com.fa26ai71.adas.marking

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

/** Kotlin CLRNet decoder == numpy decoder (which == official decoder, < 1 px) on the 5 frozen export fixtures. */
class ClrnetDecoderTest {
    @Test
    fun decoderMatchesNumpyReference() = check("marking/golden_clrnet.json", ClrnetDecoder.IMG_W)

    /** E5 L-a 640x256 export: lane NMS in 640-px units (numpy img_w 640 == official decoder, < 0.03 px). */
    @Test
    fun decoderMatchesNumpyReferenceAt640() = check("marking/golden_clrnet640.json", 640)

    private fun check(resource: String, imgW: Int) {
        val g = JSONObject(String(javaClass.classLoader!!.getResourceAsStream(resource)!!.readBytes()))
        val fx = g.getJSONArray("fixtures")
        for (i in 0 until fx.length()) {
            val f = fx.getJSONObject(i)
            val rows = f.getJSONArray("pred")
            val pred = FloatArray(rows.length() * ClrnetDecoder.ROW)
            for (r in 0 until rows.length()) { val row = rows.getJSONArray(r); for (c in 0 until ClrnetDecoder.ROW) pred[r * ClrnetDecoder.ROW + c] = row.getDouble(c).toFloat() }
            val got = ClrnetDecoder.decode(pred, imgW)
            val exp = f.getJSONArray("lanes")
            assertEquals("lane count ${f.getString("id")}", exp.length(), got.size)
            for (l in 0 until exp.length()) {
                val e = exp.getJSONArray(l)
                assertEquals("points ${f.getString("id")}/$l", e.length(), got[l].size)
                for (k in 0 until e.length()) {
                    assertEquals(e.getJSONArray(k).getDouble(0), got[l][k].first, 1e-3)
                    assertEquals(e.getJSONArray(k).getDouble(1), got[l][k].second, 1e-6)
                }
            }
        }
    }
}
