package com.fa26ai71.adas.proto

/**
 * Interactive defaults (app opened by a user, no headless extras): app default since amendment 3 (F13), headless runs keep
 * their explicit extras. Decision: app_fps_protocol_v1 amendment_3 default_change_rule, winner F13 (docs/reports/app/app_fps_v1.md).
 * [FpsConfig.fromExtras] defaults and [PROTO_LANE_DEFAULT] (headless) are unchanged, the registered variants F0..F12S rely on them.
 */
object AppDefaults {
    /** amendment 13 D2 (offline 7/7 PASS, phone ABBA D13 PASS 2026-11-21, owner approved the A/B video 2026-11-21);
     *  rollback: "ufldv2s800_htp" (still selectable with the lane_model extra) */
    const val LANE_MODEL = "ufldv2s800_a13d2_htp"
    const val THERMAL_POLICY = "app_v9"
    const val DET_SCHEDULE = "adaptive"
    const val LANE_EVERY = FpsConfig.LANE_EVERY_SPEED
    const val LANE_SMOOTH = "v2"
    /** a73_adapt_v1 winner X1 = D-d (gates PASS, parity r2 PASS b209f74); rollback: "544x960_fp16" */
    const val DET_VARIANT = "544x960_fp16_dd"
    /** amendment 4 B1 (offline: breaks 181 -> 116 /min, jitter p90 8.4 -> 5.1 px; phone F16 gates PASS 2026-11-19): display only */
    const val BOX_SMOOTH = "on"
    /** amendment 4c/4d S1/S1b NOT default: phone F16 warns on 34 tracks vs 4 (per-track TTC of far new tracks, e.g. 1.8 s at 100 m) */
    const val LEAD_DEBOUNCE = "off"

    /**
     * amendment 16 (G1): the measured TTC stack S0. Rule (default_change): "after the ABBA and only with the owner's approval of the A/B
     * video: one commit sets the interactive defaults to the winner (B if it passes, else A = S0)". ABBA G1 (B1,A1,A2,B2, 2026-11-22):
     * B = S0 + lane_every 3 failed G3 >= A - 0.02 (0.922 vs 0.947, PASS_conditional under 12c); owner chose A = S0 after the video.
     * Rollback: settings dialog range "app" / ttc "app", or revert this commit (ttc_gate "off").
     */
    const val RANGE = "v2m"
    const val TTC = "ekf_h"
    const val TTC_GATE = TtcGate.MODE_ON40

    /**
     * amendment 26 (G7): lead selection without an ego lane = geo_hold. ABBA G7 (A1,B1,B2,A2, 2026-11-23, battery) PASS all
     * amendment-10 gates: lead_agree vs PC 0.766 -> 0.797, lead TTC MAE 0.978 -> 0.890, real 2/2, false 0/0, G3 0.951 / 0.953.
     * Owner approved the A/B video (E:/week_runs/ab_g7/ab_g7.mp4) 2026-11-23. Rollback: "app" (still selectable with the lead extra).
     */
    const val LEAD = "geo_hold"

    /**
     * amendment 59 S12 (OSM divided-road onset gate, m = 2): offline LOSO PASS (26.2 -> 24.2 invalid/h, 0/87 threats lost), Kotlin parity
     * 246/246; ABBA 2026-11-25 frame Hz / battery PASS, false / real FAIL (run-to-run variation, B_r1 had 0 blocks). Owner decision
     * 2026-11-25: S12 is the interactive default (protocol amendment_59.default_change_s12, ABBA FAIL disclosed, no A/B video).
     * Needs assets/osm_divided_hcm.bin (generated, gitignored); without it or outside the table S12 never blocks. Rollback: "off".
     */
    const val ONSET_GATE = "s12"

    fun interactiveRunConfig(): RunConfig = RunConfig(range = RANGE, ttc = TTC, lead = LEAD, onsetGate = ONSET_GATE)

    fun interactiveFps(): FpsConfig = FpsConfig(
        detSchedule = DET_SCHEDULE,
        laneEvery = LANE_EVERY,
        laneSmooth = LANE_SMOOTH,
        boxSmooth = BOX_SMOOTH,
        leadDebounce = LEAD_DEBOUNCE,
        ttcGate = TTC_GATE,
        laneLog = false,
    )
}
