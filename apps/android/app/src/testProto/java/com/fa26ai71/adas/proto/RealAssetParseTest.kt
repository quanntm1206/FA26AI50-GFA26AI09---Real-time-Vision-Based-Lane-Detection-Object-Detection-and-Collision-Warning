package com.fa26ai71.adas.proto

import com.fa26ai71.adas.inference.DeploymentModelManifest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets

class RealAssetParseTest {
    @Test
    fun parseRealSizePriorAsset() {
        val text = load("size_prior_v1.json")
        val prior = RangeSizePrior.fromJson(text)
        assertNotNull(prior.priorFor("car"))
        assertNotNull(prior.priorFor("pedestrian")) // alias -> person
        val fy = RangeSizePrior.fyForFrameWidth(1280)
        val est = prior.estimate("car", boxHeightPx = 80.0, fy = fy, bumperOffsetM = 1.6)
        assertNotNull(est)
        assertTrue(est!!.rangeM > 0.0)
        assertTrue(est.sigmaM > 0.0)
    }

    @Test
    fun parseRealSafeGapRuleAsset() {
        val text = load("safe_gap_rule_v2.json")
        val rule = SafeGapRule.fromJson(text)
        val (gap60, ruleId, _) = rule.requiredGapM(60.0 / 3.6, adverse = false)
        assertEquals(35.0, gap60!!, 1e-6)
        assertEquals("vn_tt38_2024_art11", ruleId)
        val (gapBelow, _, _) = rule.requiredGapM(50.0 / 3.6, adverse = false)
        assertEquals(2.0 * (50.0 / 3.6), gapBelow!!, 1e-6)
        val (gapAdv, _, reasons) = rule.requiredGapM(70.0 / 3.6, adverse = true)
        assertEquals(55.0 * 2.0, gapAdv!!, 1e-6)
        assertTrue(reasons.any { it.contains("ADVERSE") })
    }

    @Test
    fun parseRealModelsManifestLaneOnly() {
        val text = load("models/models_manifest.json")
        val assets = DeploymentModelManifest.decodeStrict(
            text,
            requiredIds = setOf("lane"),
            allowedIds = setOf("detector", "lane"),
        )
        assertEquals(1, assets.size)
        assertEquals("lane", assets.single().id)
        assertEquals("ufld-r18", assets.single().modelType)
        assertTrue(assets.single().assetPath.startsWith("models/"))
        assertEquals(64, assets.single().expectedSha256!!.length)
    }

    @Test
    fun parseRealPhoneModelsManifest() {
        val text = load("models/phone_models_manifest.json")
        val root = org.json.JSONObject(text)
        assertTrue(root.getJSONArray("class_names").length() >= 8)
        val models = root.getJSONArray("models")
        var found320 = false
        for (i in 0 until models.length()) {
            if (models.getJSONObject(i).getInt("imgsz") == 320) {
                found320 = true
                assertEquals(64, models.getJSONObject(i).getString("sha256").length)
            }
        }
        assertTrue(found320)
    }

    private fun load(path: String): String {
        val stream = javaClass.classLoader!!.getResourceAsStream(path)
            ?: error("missing classpath resource $path")
        return stream.bufferedReader(StandardCharsets.UTF_8).readText()
    }
}
