package com.fa26ai71.adas.proto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** prototype_v2_alerts: [TailgateTier] equals scripts/phone/headway_tier.py tier_on (h 0.8) on the golden sequences of tailgate_golden.py. */
class TailgateTierTest {
    @Test
    fun parityWithPythonTierOn() {
        val text = javaClass.classLoader!!.getResourceAsStream("tailgate_golden.json")!!.bufferedReader().use { it.readText() }
        val j = org.json.JSONObject(text)
        val cases = j.getJSONArray("cases")
        var onRows = 0
        for (c in 0 until cases.length()) {
            val k = cases.getJSONObject(c)
            val t = k.getJSONArray("t"); val r = k.getJSONArray("range"); val v = k.getJSONArray("v"); val on = k.getJSONArray("on")
            val tier = TailgateTier(h = j.getDouble("h"), holdS = j.getDouble("hold_s"), vMin = j.getDouble("v_min"))
            for (i in 0 until t.length()) {
                val got = tier.update(t.getDouble(i), if (r.isNull(i)) null else r.getDouble(i), if (v.isNull(i)) null else v.getDouble(i))
                assertEquals("seed ${k.getInt("seed")} row $i", on.getBoolean(i), got)
                if (got) onRows++
            }
        }
        assertTrue(onRows > 50)
    }
}
