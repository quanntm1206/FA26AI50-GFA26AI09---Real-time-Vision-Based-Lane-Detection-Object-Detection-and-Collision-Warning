package com.fa26ai71.adas.proto.depth

import org.json.JSONObject

/** bias / spread sigma(Z) = a + b*Z (floor sigma_min) of one distance cue, dtt.fusion.fit_cue (frozen in protocol_v6.json). */
data class CueParams(val bias: Double, val a: Double, val b: Double, val sigmaMin: Double)

data class FucParams(
    val cueV2m: CueParams,
    val cueGpc: CueParams,
    val cameraHeightM: Double,
    val horizonOffsetPx: Double,
    val gpMinPx: Double,
    val gpBottomEdgePx: Double,
    val minDetBoxHPx: Double,
    val offsetWindow: Int,
    val offsetMinN: Int,
    val ratioLo: Double,
    val ratioHi: Double,
)

data class KfParams(
    val sigmaE: Double, val sigmaA: Double, val saMin: Double, val saMax: Double, val sigmaL0: Double, val sigmaR0: Double,
    val gateNis: Double, val maxSkips: Int, val maxJump: Double, val maxGapS: Double, val maxRT: Double, val minAge: Int,
    val warnOffS: Double, val criticalOffS: Double, val minHoldS: Double,
)

data class TtcParams(
    val fps: Double, val window: Int, val maxTtcS: Double, val warnS: Double, val criticalS: Double, val minClosingMps: Double,
    val kf: KfParams,
)

/** Asset assets/depth_ttc_v1.json written by scripts/phone/make_depth_ttc_golden.py (values + source sha256 of dtt / pipeline). */
data class DepthTtcParams(
    val priorsM: Map<String, Double>,
    val classToPrior: Map<String, String>,
    val fuc: FucParams,
    val ttc: TtcParams,
    val sources: JSONObject,
) {
    /** Near-face height H (m) of a detector class, or null when the class has no prior (not ranged). */
    fun heightM(cls: String): Double? = classToPrior[cls]?.let { priorsM[it] }

    companion object {
        const val ASSET = "depth_ttc_v1.json"

        private fun cue(o: JSONObject) = CueParams(o.getDouble("bias"), o.getDouble("a"), o.getDouble("b"), o.getDouble("sigma_min"))

        fun parse(text: String): DepthTtcParams {
            val j = JSONObject(text)
            val pri = j.getJSONObject("priors_m")
            val map = j.getJSONObject("class_to_prior")
            val f = j.getJSONObject("fuc")
            val ratio = f.getJSONArray("offset_ratio_range")
            val t = j.getJSONObject("ttc")
            val k = t.getJSONObject("kf")
            return DepthTtcParams(
                priorsM = pri.keys().asSequence().associateWith { pri.getDouble(it) },
                classToPrior = map.keys().asSequence().associateWith { map.getString(it) },
                fuc = FucParams(
                    cue(f.getJSONObject("cue_v2m")), cue(f.getJSONObject("cue_gpc")), f.getDouble("camera_height_m"),
                    f.getDouble("horizon_offset_px"), f.getDouble("gp_min_px"), f.getDouble("gp_bottom_edge_px"),
                    f.getDouble("min_det_box_h_px"), f.getInt("offset_window"), f.getInt("offset_min_n"),
                    ratio.getDouble(0), ratio.getDouble(1),
                ),
                ttc = TtcParams(
                    t.getDouble("fps"), t.getInt("window"), t.getDouble("max_ttc_s"), t.getDouble("warn_s"), t.getDouble("critical_s"),
                    t.getDouble("min_closing_mps"),
                    KfParams(
                        k.getDouble("sigma_e"), k.getDouble("sigma_a"), k.getDouble("sa_min"), k.getDouble("sa_max"),
                        k.getDouble("sigma_l0"), k.getDouble("sigma_r0"), k.getDouble("gate_nis"), k.getInt("max_skips"),
                        k.getDouble("max_jump"), k.getDouble("max_gap_s"), k.getDouble("max_rT"), k.getInt("min_age"),
                        k.getDouble("warn_off_s"), k.getDouble("critical_off_s"), k.getDouble("min_hold_s"),
                    ),
                ),
                sources = j.getJSONObject("sources"),
            )
        }
    }
}
