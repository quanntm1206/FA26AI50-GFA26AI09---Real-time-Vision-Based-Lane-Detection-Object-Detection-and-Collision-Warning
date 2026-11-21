package com.fa26ai71.adas.proto.depth

import android.content.res.AssetManager
import org.json.JSONObject

/** dtt.v12.truncation parameters of mode D4 (ladder_params.json modes.D4.d4). */
data class TruncParams(
    val marginPx: Double,
    val inflH: Double,
    val useWidth: Boolean,
    val inflW: Double,
    val recal: Boolean,
)

/** modes.D4 of ladder_params.json: self-calibrated ground-cue offsets per camera key, fitted cue parameters, truncation parameters. */
data class D4Mode(
    val offsets: Map<String, Double>,
    /** cue name (v2m, gpc, v2m_side, v2m_cut, wid) -> bias / sigma(Z) parameters (dtt.fusion.fit_cue). */
    val cues: Map<String, CueParams>,
    val trunc: TruncParams,
)

/** ladder_params.json, the parts reached from mode "D4" with the "cy" horizon (dtt.v12.ladder). */
data class LadderParams(
    val h1: Map<String, Double>,
    val w1: Map<String, Double>,
    val camH: Double,
    val gpMinPx: Double,
    val gpBottomEdgePx: Double,
    val d4: D4Mode,
)

/** deploy.json depth block (dtt.v13.online.OnlineDepth: label-free calibration schedule and the D5 measurement noise). */
data class D5DepthParams(
    val calibEveryFrames: Int,
    val minDets: Int,
    val calibWindow: Int,
    val kappa: Double,
    val floor: Double,
)

/**
 * Asset assets/d5_v13.json (copied from the v13 deploy bundle): D5 depth = dtt.v13.online.OnlineDepth mode "math"
 * (D4 ladder + per-track HybridEKF). Values are used exactly as the reference reads them; ladder.cam_h is the camera height
 * of the ladder (not the app's camera height).
 */
data class D5Params(
    val ladder: LadderParams,
    /** KITTI prior class -> near-face height (m), the z_hint of the EKF (online.load_priors). */
    val priorsM: Map<String, Double>,
    val ekf: KfParams,
    val depth: D5DepthParams,
    val sources: JSONObject,
) {
    companion object {
        const val ASSET = "d5_v13.json"

        /** online.DEFAULT_H: prior height (m) of a class without a prior. */
        const val DEFAULT_H = 1.6

        private fun doubles(o: JSONObject): Map<String, Double> = o.keys().asSequence().associateWith { o.getDouble(it) }

        private fun cue(o: JSONObject) = CueParams(o.getDouble("bias"), o.getDouble("a"), o.getDouble("b"), o.getDouble("sigma_min"))

        fun fromJson(j: JSONObject): D5Params {
            val l = j.getJSONObject("ladder")
            // fail closed: only the principal-point horizon of mode D4 is ported
            val horizon = l.getString("d4_horizon")
            require(horizon == "cy") { "d5 d4_horizon $horizon (only cy is ported)" }
            val m = l.getJSONObject("modes").getJSONObject("D4")
            val cues = m.getJSONObject("cues")
            val d4 = m.getJSONObject("d4")
            val pri = j.getJSONObject("priors")
            val k = j.getJSONObject("ekf_params")
            val dp = j.getJSONObject("depth")
            return D5Params(
                ladder = LadderParams(
                    h1 = doubles(l.getJSONObject("H1")),
                    w1 = doubles(l.getJSONObject("W1")),
                    camH = l.getDouble("cam_h"),
                    gpMinPx = l.getDouble("gp_min_px"),
                    gpBottomEdgePx = l.getDouble("gp_bottom_edge_px"),
                    d4 = D4Mode(
                        offsets = doubles(m.getJSONObject("offsets")),
                        cues = cues.keys().asSequence().associateWith { cue(cues.getJSONObject(it)) },
                        trunc = TruncParams(
                            d4.getDouble("margin_px"), d4.getDouble("infl_h"), d4.getBoolean("use_width"),
                            d4.getDouble("infl_w"), d4.getBoolean("recal"),
                        ),
                    ),
                ),
                // online.load_priors: d.get("priors", d)
                priorsM = doubles(pri.optJSONObject("priors") ?: pri),
                ekf = KfParams(
                    k.getDouble("sigma_e"), k.getDouble("sigma_a"), k.getDouble("sa_min"), k.getDouble("sa_max"),
                    k.getDouble("sigma_l0"), k.getDouble("sigma_r0"), k.getDouble("gate_nis"), k.getInt("max_skips"),
                    k.getDouble("max_jump"), k.getDouble("max_gap_s"), k.getDouble("max_rT"), k.getInt("min_age"),
                    k.getDouble("warn_off_s"), k.getDouble("critical_off_s"), k.getDouble("min_hold_s"),
                ),
                depth = D5DepthParams(
                    dp.getInt("calib_every_frames"), dp.getInt("min_dets"), dp.getInt("calib_window"),
                    dp.getDouble("d5_kappa"), dp.getDouble("d5_floor"),
                ),
                sources = j.getJSONObject("sources"),
            )
        }

        fun parse(text: String): D5Params = fromJson(JSONObject(text))

        fun load(assets: AssetManager): D5Params = parse(assets.open(ASSET).bufferedReader().use { it.readText() })
    }
}
