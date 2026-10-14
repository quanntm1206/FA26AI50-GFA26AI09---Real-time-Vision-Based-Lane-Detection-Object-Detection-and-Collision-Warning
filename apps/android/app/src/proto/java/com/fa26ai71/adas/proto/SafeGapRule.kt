package com.fa26ai71.adas.proto

import org.json.JSONObject
import kotlin.math.abs

data class SafeGapAssessment(
    val state: String,
    val requiredGapM: Double?,
    val requiredGapLoM: Double?,
    val requiredGapHiM: Double?,
    val rangeM: Double?,
    val marginM: Double?,
    val ruleId: String,
    val reasonCodes: List<String>,
)

class SafeGapRule(private val rule: JSONObject) {
    private val schema: String = rule.optString("schema")
    private val table: List<Triple<Double, Double, Double>>
    private val belowSeconds: Double
    private val above120Gap: Double
    private val above120Reason: String
    private val adverseFactor: Double
    private val adverseReason: String
    private val adverseApplies: Set<String>

    init {
        require(schema == "quan-safe-gap-rule-v1" || schema == "quan-safe-gap-rule-v2") {
            "unexpected schema $schema"
        }
        val arr = rule.getJSONArray("table_kmh_m")
        table = (0 until arr.length()).map { i ->
            val row = arr.getJSONArray(i)
            Triple(row.getDouble(0), row.getDouble(1), row.getDouble(2))
        }
        belowSeconds = rule.getJSONObject("below_60_rule").getDouble("seconds")
        val above = rule.getJSONObject("above_120")
        above120Gap = above.getDouble("gap_m")
        above120Reason = above.getString("reason_code")
        val policy = rule.optJSONObject("adverse_policy")
        adverseFactor = policy?.optDouble("factor", 2.0) ?: 2.0
        adverseReason = rule.optString(
            "adverse_conditions_reason_code",
            "ADVERSE_CONDITIONS_LARGER_GAP_REQUIRED",
        )
        val applies = policy?.optJSONArray("applies_to")
        adverseApplies = if (applies == null) {
            emptySet()
        } else {
            (0 until applies.length()).map { applies.getString(it) }.toSet()
        }
    }

    companion object {
        fun fromJson(text: String): SafeGapRule = SafeGapRule(JSONObject(text))
    }

    fun requiredGapM(
        speedMps: Double?,
        adverse: Boolean = false,
        condition: String? = null,
    ): Triple<Double?, String, List<String>> {
        if (speedMps == null || speedMps.isNaN() || speedMps < 0.0) {
            return Triple(null, "none", listOf("NO_SPEED"))
        }
        val v = speedMps
        val vKmh = v * 3.6
        val reasons = mutableListOf<String>()
        var gap: Double
        var ruleId: String
        when {
            vKmh < 60.0 -> {
                gap = belowSeconds * v
                ruleId = "time_headway_2s"
            }
            abs(vKmh - 60.0) < 1e-9 -> {
                gap = table[0].third
                ruleId = "vn_tt38_2024_art11"
            }
            vKmh > 120.0 -> {
                gap = above120Gap
                ruleId = "vn_tt38_2024_art11"
                reasons += above120Reason
            }
            else -> {
                var found: Double? = null
                for (i in 1 until table.size) {
                    val (lo, hi, g) = table[i]
                    if (lo < vKmh && vKmh <= hi) {
                        found = g
                        break
                    }
                }
                requireNotNull(found) { "speed $vKmh km/h not covered by table" }
                gap = found
                ruleId = "vn_tt38_2024_art11"
            }
        }
        val adverseActive = adverse || (condition != null && condition in adverseApplies)
        if (adverseActive && schema == "quan-safe-gap-rule-v2") {
            gap *= adverseFactor
            reasons += adverseReason
            reasons += "ADVERSE_POLICY_X2"
            ruleId = "$ruleId+adverse_x2"
        } else if (adverseActive) {
            reasons += adverseReason
        }
        return Triple(gap, ruleId, reasons)
    }

    fun assess(
        rangeM: Double?,
        rangeSigmaM: Double?,
        speedMps: Double?,
        speedSigmaMps: Double?,
        adverse: Boolean = false,
        k: Double = 0.0,
        condition: String? = null,
    ): SafeGapAssessment {
        if (speedMps == null || speedMps.isNaN() || speedMps < 0.0) {
            return SafeGapAssessment(
                state = "UNKNOWN",
                requiredGapM = null,
                requiredGapLoM = null,
                requiredGapHiM = null,
                rangeM = rangeM,
                marginM = null,
                ruleId = "none",
                reasonCodes = listOf("NO_SPEED"),
            )
        }
        val v = speedMps
        val sv = speedSigmaMps ?: 0.0
        val (req, ruleId, reasons) = requiredGapM(v, adverse, condition)
        val loSpeed = maxOf(v - k * sv, 0.0)
        val hiSpeed = v + k * sv
        val (reqLo, _, _) = requiredGapM(loSpeed, adverse, condition)
        val (reqHi, _, _) = requiredGapM(hiSpeed, adverse, condition)
        if (rangeM == null || rangeM.isNaN()) {
            return SafeGapAssessment(
                state = "UNKNOWN",
                requiredGapM = req,
                requiredGapLoM = reqLo,
                requiredGapHiM = reqHi,
                rangeM = null,
                marginM = null,
                ruleId = ruleId,
                reasonCodes = (reasons + "NO_LEAD_RANGE").distinct(),
            )
        }
        val r = rangeM
        val sr = rangeSigmaM ?: 0.0
        val state = when {
            r + k * sr < (reqLo ?: Double.POSITIVE_INFINITY) -> "TOO_CLOSE"
            r - k * sr >= (reqHi ?: Double.NEGATIVE_INFINITY) -> "SAFE"
            else -> "UNCERTAIN"
        }
        return SafeGapAssessment(
            state = state,
            requiredGapM = req,
            requiredGapLoM = reqLo,
            requiredGapHiM = reqHi,
            rangeM = r,
            marginM = req?.let { r - it },
            ruleId = ruleId,
            reasonCodes = reasons,
        )
    }
}
