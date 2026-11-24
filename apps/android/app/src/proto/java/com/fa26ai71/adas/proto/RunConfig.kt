package com.fa26ai71.adas.proto

import org.json.JSONObject

/**
 * Range / TTC estimator choice of one AdasTest run (app_test_protocol_v1, group B/C), from intent extras or the settings dialog.
 * Lane, detector, thermal and source stay in HeadlessStream / BenchExtras; this holds only the new axes.
 * range: app = RangeSizePrior (unchanged) | v2m = Z = fy*H_near[class]/h | fuc = V2-M fused with the self-calibrated ground cue
 *        | d5 = D4 ladder depth (self-calibrated ground cue, truncation-aware) filtered per track (dtt.v13.online OnlineDepth math).
 * ttc:   app = TtcEstimator on the lead range history | ls5 = ln h slope over 5 frames | ekf_h = EKF on [ln h, 1/TTC] + hysteresis.
 * fy/cx/cy/camH/bumperM: KITTI replay intrinsics (null = the app's own fy, frame centre, camera profile height, bumper setting).
 */
data class RunConfig(
    val range: String = "app",
    val ttc: String = "app",
    val fy: Double? = null,
    val cx: Double? = null,
    val cy: Double? = null,
    val camH: Double? = null,
    val bumperM: Double? = null,
    /** lead selection without an ego lane: app = frame-fraction corridor | geo = GeoCorridor | geo_hold = geo + LeadHold release off-corridor. */
    val lead: String = "app",
    /** amendment 49 / 59: onset gate on the lead warning: off (default) | s9 = S9Gate (oncoming-left onset block) with the online camera calibration | s12 = S12Gate (divided-road onset block, OSM road table + gps_csv lat / lon / bearing_deg or the live location) with the same calibration. */
    val onsetGate: String = "off",
) {
    fun toJson(): JSONObject = JSONObject().put("range", range).put("ttc", ttc)
        .put("fy", fy ?: JSONObject.NULL).put("cx", cx ?: JSONObject.NULL).put("cy", cy ?: JSONObject.NULL)
        .put("cam_h", camH ?: JSONObject.NULL).put("bumper_m", bumperM ?: JSONObject.NULL).put("lead", lead).also { if (onsetGate != "off") it.put("onset_gate", onsetGate) }

    companion object {
        val RANGES = setOf("app", "v2m", "fuc", "d5")
        val TTCS = setOf("app", "ls5", "ekf_h")
        val LEADS = setOf("app", "geo", "geo_hold")
        val ONSET_GATES = setOf("off", "s9", "s12")

        fun fromExtras(extras: Map<String, String?>): RunConfig {
            fun str(k: String) = extras[k]?.trim()?.ifEmpty { null }
            fun num(k: String) = str(k)?.let { requireNotNull(it.toDoubleOrNull()) { "$k not a number: $it" } }
            val range = str("range") ?: "app"
            val ttc = str("ttc") ?: "app"
            require(range in RANGES) { "range $range" }
            require(ttc in TTCS) { "ttc $ttc" }
            val lead = str("lead") ?: "app"
            require(lead in LEADS) { "lead $lead" }
            val onsetGate = str("onset_gate") ?: "off"
            require(onsetGate in ONSET_GATES) { "onset_gate $onsetGate" }
            val c = RunConfig(range, ttc, num("fy"), num("cx"), num("cy"), num("cam_h"), num("bumper_m"), lead, onsetGate)
            // an explicit fy without cy would mix replay intrinsics with the app's frame-centre horizon
            require(!(range == "fuc" && c.fy != null && c.cy == null)) { "range fuc with fy needs cy" }
            return c
        }
    }
}
