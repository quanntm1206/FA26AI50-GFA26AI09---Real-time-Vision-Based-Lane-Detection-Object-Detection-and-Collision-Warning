package com.fa26ai71.adas.proto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets

class SafeGapRuleTest {
    @Test
    fun goldenRequiredGapAndAssess() {
        val golden = load("proto/safe_gap_golden.json")
        val rule = SafeGapRule.fromJson(golden.getJSONObject("rule").toString())
        val req = golden.getJSONArray("required_gap")
        for (i in 0 until req.length()) {
            val e = req.getJSONObject(i)
            val speedKmh = e.getDouble("speed_kmh")
            val adverse = e.getBoolean("adverse")
            val (gap, ruleId, _) = rule.requiredGapM(speedKmh / 3.6, adverse)
            assertEquals("gap @$speedKmh adverse=$adverse", e.getDouble("required_gap_m"), gap!!, 1e-6)
            assertEquals(e.getString("rule_id"), ruleId)
        }
        val assess = golden.getJSONArray("assess")
        for (i in 0 until assess.length()) {
            val e = assess.getJSONObject(i)
            val speed = if (e.isNull("speed_kmh")) null else e.getDouble("speed_kmh") / 3.6
            val speedSig = if (e.isNull("speed_sigma_kmh")) null else e.getDouble("speed_sigma_kmh") / 3.6
            val range = if (e.isNull("range_m")) null else e.getDouble("range_m")
            val rangeSig = if (e.isNull("range_sigma_m")) null else e.getDouble("range_sigma_m")
            val a = rule.assess(range, rangeSig, speed, speedSig, adverse = false, k = 0.0)
            assertEquals(e.getString("state"), a.state)
            if (e.isNull("required_gap_m")) {
                assertTrue(a.requiredGapM == null)
            } else {
                assertEquals(e.getDouble("required_gap_m"), a.requiredGapM!!, 1e-6)
            }
            if (e.isNull("margin_m")) {
                assertTrue(a.marginM == null)
            } else {
                assertEquals(e.getDouble("margin_m"), a.marginM!!, 1e-6)
            }
        }
    }

    private fun load(path: String): JSONObject {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing $path")
        return JSONObject(stream.bufferedReader(StandardCharsets.UTF_8).readText())
    }
}
