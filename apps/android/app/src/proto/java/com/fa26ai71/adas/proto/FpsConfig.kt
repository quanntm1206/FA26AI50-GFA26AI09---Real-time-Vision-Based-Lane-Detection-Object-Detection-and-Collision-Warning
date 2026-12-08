package com.fa26ai71.adas.proto

import org.json.JSONObject

/**
 * app_fps_protocol_v1 amendment 1 headless extras. detSchedule: off | adaptive | fixed (DetSchedule); detEvery: interval of
 * "fixed" (1..3); gpuBackend: auto | opencl | gl (GpuDelegateFactory.Options.setForceBackend; auto = LiteRT's choice);
 * laneEvery: 0 = the thermal policy's lane spacing, else run the lane every N inferred frames (3, 5, 8).
 */
data class FpsConfig(
    val detSchedule: String = "off",
    val detEvery: Int = 1,
    val gpuBackend: String = "auto",
    val laneEvery: Int = 0,
    val laneSmooth: String = "v1",
    /** lane_log (amendment 2): write lanes.csv (one row per lane result) for the per-frame G3; always on with lane_smooth=v2 / v3 */
    val laneLog: Boolean = false,
    /** lane_curve (amendment 4, L1): off = lane points as the cleaner outputs them; on = the cleaner's fitted curve sampled every 10 px */
    val laneCurve: String = "off",
    /** lane_source (amendment 4, L3): last = lead / ego / lane events use the last lane result; hud = the lanes the HUD draws at the frame time */
    val laneSource: String = "last",
    /** lane_every_max (amendment 4, L3): 0 = no cap, else 2..8: upper limit of the speed spacing (lane_every=speed only) */
    val laneEveryMax: Int = 0,
    /** box_smooth (amendment 4, B1): off | on = HUD boxes drawn through [BoxSmoother]; tracks.csv, warnings, TTC and lead never see it */
    val boxSmooth: String = "off",
    /** lane_rowfilter (amendment 4b, C1): off | on = LaneRowFilter on the decoded lanes before the cleaner, every lane_smooth mode */
    val laneRowfilter: String = "off",
    /** lane_occlusion (amendment 4b, O1): off | on = LaneOcclusion with the detector boxes, after the row filter and before the cleaner */
    val laneOcclusion: String = "off",
    /** lead_debounce (amendment 4c, S1): off | on = [LeadDebounce] after LeadSelector / LeadHold; display, tracks.csv, events and TTC follow the debounced lead */
    val leadDebounce: String = "off",
    /**
     * ttc_gate (amendment 5, S1c; amendment_5c, S1d): off | on = [TtcGate] (history >= 1 s, range <= 60 m) on the TTC of the lead |
     * on40 = S1d (range <= 40 m and TTC dropped when range / ttc > 25 m/s); off = bit-identical to amendment 4d
     */
    val ttcGate: String = "off",
    /** cutin (amendment 5, CI): off | on = [CutInDetector] after lead selection; HUD orange box + "CUT-IN" + beep, events.csv kind "cutin"; off = bit-identical to before */
    val cutin: String = "off",
    /** lane_window (amendment 5, SD): 1 | 2 | 3 = cells each side of the argmax in UfldV2Decoder's softmax-weighted mean; 1 = bit-identical to before */
    val laneWindow: Int = 1,
    /** lane_hud_smooth (amendment 5, HS): off | on = HUD lanes drawn through [com.fa26ai71.adas.marking.LaneHudSmoother]; decisions, lanes.csv, lead and events never see it */
    val laneHudSmooth: String = "off",
    /**
     * lane_vp (amendment 6, VP): off | on = [com.fa26ai71.adas.marking.LanePlausibility] on the decoded lanes (vanishing-point distance, jitter,
     * ego width against the virtual lane, truncation at the lead box) after lane_rowfilter / lane_occlusion and before the cleaner. The VP
     * estimator runs in every mode and lanes.csv always gets its vp_x / vp_y columns; off = lanes bit-identical to before
     */
    val laneVp: String = "off",
    /**
     * lane_virtual (amendment 6, VL): off | on = display fallback: when no plausible ego lane pair survives for > 300 ms the HUD draws the virtual
     * corridor (stored / vl_cal calibration, else the car-width geometry) and a horizon line instead of the real lanes, see [VirtualFallback].
     * VL = VP + the fallback, so on also runs the lane_vp filter ([laneVpFilterOn]). Display only; off = bit-identical to before
     */
    val laneVirtual: String = "off",
    /**
     * lead_ext (amendment_7 P1 / amendment_7b P1b): off | p1 = in the ego-lane polygon a candidate <= 40 m above the top lane point is tested
     * against the line from that point to (W/2, y_horizon*H) instead of the vertical extension | p1b = p1 + the same in LeadHold and lanes
     * with < 5 points ignored for the ego pair ([LeadExt]). off = bit-identical lead selection
     */
    val leadExt: String = "off",
    /**
     * fps_cap (amendment 9, frequency sweep): 0 = the thermal policy's frame cap only; else a fixed frame-rate cap (FPS) applied as
     * min(policy cap, fps_cap), so the thermal policy can still lower it. 0 = bit-identical to before
     */
    val fpsCap: Int = 0,
    /**
     * lane_exist_margin (amendment 11, A1): 0 = UfldV2Decoder keeps rows with exist_on > exist_off only (bit-identical); tau > 0 also keeps a row
     * with exist_on - exist_off > -tau that continues a kept row (<= 2 rows below, argmax within 3 cells)
     */
    val laneExistMargin: Double = 0.0,
    /** lane_grow (amendment 11, A2): far-end grow rate of LaneSmoother v2 per result, 0.3 (as before) | 1 (at once) */
    val laneGrow: Double = 0.3,
    /** lead_hold_recheck (amendment 11, L2): off | on = a held lead <= 40 m outside the ego polygon (with the P1 extension) is dropped */
    val leadHoldRecheck: String = "off",
    /** htp_perf (amendment 12, H1): QNN EP htp_performance_mode of the HTP lane session; burst = as before (bit-identical) */
    val htpPerf: String = "burst",
    /**
     * tracker (amendment 29): simple = [SimpleTracker] (greedy IoU, as before, bit-identical) | bt = [ByteTrackLite] (Ultralytics ByteTrack:
     * Kalman filter, two-stage association, lost-track buffer); AdasPipeline.setTracker
     */
    val tracker: String = "simple",
    /**
     * two_tier (amendment 77): off | visual = the drawn alert tier of the lead is max(lead level, N* level) of [NaiveShadow] (NAIVE range /
     * TTC on the same lead); sounds, tracks.csv, events and every decision stay on the lead level. off = nothing computed (bit-identical)
     */
    val twoTier: String = "off",
) {
    fun toJson(): JSONObject = JSONObject().put("det_schedule", detSchedule).put("det_every", detEvery)
        .put("gpu_backend", gpuBackend).put("lane_every", if (laneEvery == LANE_EVERY_SPEED) "speed" else laneEvery)
        .put("lane_smooth", laneSmooth).put("lane_log", if (laneLog) "on" else "off").put("lane_curve", laneCurve)
        .put("lane_source", laneSource).put("lane_every_max", laneEveryMax).put("box_smooth", boxSmooth)
        .put("lane_rowfilter", laneRowfilter).put("lane_occlusion", laneOcclusion).put("lead_debounce", leadDebounce)
        .put("ttc_gate", ttcGate).put("cutin", cutin).put("lane_window", laneWindow).put("lane_hud_smooth", laneHudSmooth)
        .put("lane_vp", laneVp).put("lane_virtual", laneVirtual).put("lead_ext", leadExt).put("fps_cap", fpsCap)
        .put("lane_exist_margin", laneExistMargin).put("lane_grow", laneGrow).put("lead_hold_recheck", leadHoldRecheck)
        .put("htp_perf", htpPerf).put("tracker", tracker).put("two_tier", twoTier)

    /** Frame-rate cap of a frame: [policyCapFps] (<= 0 = none) limited by [fpsCap] when it is set; <= 0 = no cap. */
    fun effectiveCapFps(policyCapFps: Double): Double = when {
        fpsCap <= 0 -> policyCapFps
        policyCapFps <= 0.0 -> fpsCap.toDouble()
        else -> minOf(policyCapFps, fpsCap.toDouble())
    }

    /** lane_smooth v2 and v3 draw the HUD lanes interpolated between lane results (AdasPipeline.hudLanes); v1 draws the lanes as they are. */
    val hudInterpolation: Boolean get() = laneSmooth == "v2" || laneSmooth == "v3"

    /** box_smooth=on */
    val boxSmoothOn: Boolean get() = boxSmooth == "on"

    /** lane_rowfilter=on */
    val laneRowfilterOn: Boolean get() = laneRowfilter == "on"

    /** lane_occlusion=on */
    val laneOcclusionOn: Boolean get() = laneOcclusion == "on"

    /** lead_debounce=on */
    val leadDebounceOn: Boolean get() = leadDebounce != "off"

    /** ttc_gate=on or on40 (any gate; [ttcGate] tells which) */
    val ttcGateOn: Boolean get() = ttcGate != "off"

    /** ttc_gate=on40 (amendment_5c, S1d) */
    val ttcGateOn40: Boolean get() = TtcGate.isOn40(ttcGate)

    /** cutin=on */
    val cutinOn: Boolean get() = cutin == "on"

    /** lane_hud_smooth=on */
    val laneHudSmoothOn: Boolean get() = laneHudSmooth == "on"

    /** lane_vp=on */
    val laneVpOn: Boolean get() = laneVp == "on"

    /** lane_virtual=on */
    val laneVirtualOn: Boolean get() = laneVirtual == "on"

    /** The plausibility filter of amendment 6 runs: lane_vp=on, or lane_virtual=on (VL = VP + the display fallback). */
    val laneVpFilterOn: Boolean get() = laneVpOn || laneVirtualOn

    /** S1 bypass ttc: on = 2.0 s (amendment 4c), on27 = 2.7 s (amendment 4d, S1b: Warning threshold) */
    val leadDebounceBypassTtcS: Double get() = if (leadDebounce == "on27") LeadDebounce.BYPASS_TTC_S1B else LeadDebounce.BYPASS_TTC_S

    companion object {
        val BACKENDS = setOf("auto", "opencl", "gl")
        /**
         * lane_smooth: v1 = LaneSmoother as in amendment 1d, v2 = hold + length smoothing + HUD interpolation (amendment 2),
         * v3 = per-slot Kalman filter on the cleaner's lane curves (amendment 4, L2)
         */
        val LANE_SMOOTH = setOf("v1", "v2", "v3")
        /** lane_curve (amendment 4, L1): off | on */
        val LANE_CURVE = setOf("off", "on")
        /** lane_source (amendment 4, L3): last | hud */
        val LANE_SOURCE = LaneSource.MODES
        /** lane_every_max (amendment 4, L3): 0 (no cap) or LaneSchedule.MIN_N..MAX_N */
        val LANE_EVERY_MAX = setOf(LaneSchedule.NO_CAP) + (LaneSchedule.MIN_N..LaneSchedule.MAX_N)
        /** box_smooth (amendment 4, B1): off | on */
        val BOX_SMOOTH = setOf("off", "on")
        /** lane_rowfilter (amendment 4b, C1) and lane_occlusion (amendment 4b, O1): off | on */
        val LANE_ROWFILTER = setOf("off", "on")
        val LANE_OCCLUSION = setOf("off", "on")
        /** lead_debounce (amendment 4c, S1): off | on */
        val LEAD_DEBOUNCE = setOf("off", "on", "on27")
        /** ttc_gate (amendment 5, S1c; amendment_5c, S1d): off | on | on40 */
        val TTC_GATE = setOf("off", "on", "on40", "on40e")
        /** cutin (amendment 5, CI): off | on */
        val CUTIN = setOf("off", "on")
        /** lane_window (amendment 5, SD): 1 | 2 | 3 */
        val LANE_WINDOW = setOf(1, 2, 3)
        /** lane_hud_smooth (amendment 5, HS): off | on */
        val LANE_HUD_SMOOTH = setOf("off", "on")
        /** lane_vp (amendment 6, VP): off | on */
        val LANE_VP = setOf("off", "on")
        /** lane_virtual (amendment 6, VL): off | on */
        val LANE_VIRTUAL = setOf("off", "on")
        /** lead_ext (amendment_7 / 7b): off | p1 | p1b */
        val LEAD_EXT = setOf("off", "p1", "p1b")
        val LANE_EVERY = setOf(0, 3, 5, 8)
        /** fps_cap (amendment 9): 0 (off) or a fixed frame cap */
        val FPS_CAP = setOf(0, 5, 8, 10, 12, 15)
        /** lane_exist_margin (amendment 11, A1) */
        val LANE_EXIST_MARGIN = setOf(0.0, 0.5, 1.0, 2.0, 3.0)
        /** lane_grow (amendment 11, A2) */
        val LANE_GROW = setOf(0.3, 1.0)
        /** lead_hold_recheck (amendment 11, L2): off | on */
        val LEAD_HOLD_RECHECK = setOf("off", "on")
        /** htp_perf (amendment 12, H1): QNN EP htp_performance_mode values */
        val HTP_PERF = setOf("burst", "sustained_high_performance", "high_performance", "balanced")
        /** tracker (amendment 29): simple | bt */
        val TRACKER = setOf("simple", "bt", "bt_k")
        /** lane_every=speed (amendment 1g, F13): spacing from ego speed, LaneSchedule */
        const val LANE_EVERY_SPEED = -1

        fun fromExtras(extras: Map<String, String?>): FpsConfig {
            fun str(k: String) = extras[k]?.trim()?.ifEmpty { null }
            fun int(k: String) = str(k)?.let { requireNotNull(it.toIntOrNull()) { "$k not an integer: $it" } }
            val sched = str("det_schedule") ?: "off"
            require(sched in DetSchedule.MODES) { "det_schedule $sched" }
            val every = int("det_every") ?: 1
            require(every in 1..3) { "det_every $every" }
            val backend = str("gpu_backend") ?: "auto"
            require(backend in BACKENDS) { "gpu_backend $backend" }
            val lane = if (str("lane_every") == "speed") LANE_EVERY_SPEED else int("lane_every") ?: 0
            require(lane in LANE_EVERY || lane == LANE_EVERY_SPEED) { "lane_every $lane" }
            val smooth = str("lane_smooth") ?: "v1"
            require(smooth in LANE_SMOOTH) { "lane_smooth $smooth" }
            val log = str("lane_log") ?: "off"
            require(log == "on" || log == "off") { "lane_log $log" }
            val curve = str("lane_curve") ?: "off"
            require(curve in LANE_CURVE) { "lane_curve $curve" }
            val source = str("lane_source") ?: "last"
            require(source in LANE_SOURCE) { "lane_source $source" }
            val everyMax = int("lane_every_max") ?: LaneSchedule.NO_CAP
            require(everyMax in LANE_EVERY_MAX) { "lane_every_max $everyMax" }
            // the cap limits the speed spacing only: with another lane_every it would silently do nothing in a registered run
            require(everyMax == LaneSchedule.NO_CAP || lane == LANE_EVERY_SPEED) { "lane_every_max $everyMax needs lane_every=speed" }
            val box = str("box_smooth") ?: "off"
            require(box in BOX_SMOOTH) { "box_smooth $box" }
            val rowfilter = str("lane_rowfilter") ?: "off"
            require(rowfilter in LANE_ROWFILTER) { "lane_rowfilter $rowfilter" }
            val occlusion = str("lane_occlusion") ?: "off"
            require(occlusion in LANE_OCCLUSION) { "lane_occlusion $occlusion" }
            val debounce = str("lead_debounce") ?: "off"
            require(debounce in LEAD_DEBOUNCE) { "lead_debounce $debounce" }
            val gate = str("ttc_gate") ?: "off"
            require(gate in TTC_GATE) { "ttc_gate $gate" }
            val cutin = str("cutin") ?: "off"
            require(cutin in CUTIN) { "cutin $cutin" }
            val window = int("lane_window") ?: 1
            require(window in LANE_WINDOW) { "lane_window $window" }
            val hudSmooth = str("lane_hud_smooth") ?: "off"
            require(hudSmooth in LANE_HUD_SMOOTH) { "lane_hud_smooth $hudSmooth" }
            val vpFilter = str("lane_vp") ?: "off"
            require(vpFilter in LANE_VP) { "lane_vp $vpFilter" }
            val virtual = str("lane_virtual") ?: "off"
            require(virtual in LANE_VIRTUAL) { "lane_virtual $virtual" }
            val leadExt = str("lead_ext") ?: "off"
            require(leadExt in LEAD_EXT) { "lead_ext $leadExt" }
            val cap = int("fps_cap") ?: 0
            require(cap in FPS_CAP) { "fps_cap $cap" }
            fun dbl(k: String) = str(k)?.let { requireNotNull(it.toDoubleOrNull()) { "$k not a number: $it" } }
            val margin = dbl("lane_exist_margin") ?: 0.0
            require(margin in LANE_EXIST_MARGIN) { "lane_exist_margin $margin" }
            val grow = dbl("lane_grow") ?: 0.3
            require(grow in LANE_GROW) { "lane_grow $grow" }
            val recheck = str("lead_hold_recheck") ?: "off"
            require(recheck in LEAD_HOLD_RECHECK) { "lead_hold_recheck $recheck" }
            val perf = str("htp_perf") ?: "burst"
            require(perf in HTP_PERF) { "htp_perf $perf" }
            val tracker = str("tracker") ?: "simple"
            require(tracker in TRACKER) { "tracker $tracker" }
            val twoTier = str("two_tier") ?: "off"
            require(twoTier in NaiveShadow.MODES) { "two_tier $twoTier" }
            return FpsConfig(
                sched, every, backend, lane, smooth, log == "on" || smooth == "v2" || smooth == "v3", curve, source, everyMax, box,
                rowfilter, occlusion, debounce, gate, cutin, window, hudSmooth, vpFilter, virtual, leadExt, cap, margin, grow, recheck, perf,
                tracker, twoTier,
            )
        }

        val KEYS = listOf(
            "det_schedule", "det_every", "gpu_backend", "lane_every", "lane_smooth", "lane_log", "lane_curve",
            "lane_source", "lane_every_max", "box_smooth", "lane_rowfilter", "lane_occlusion",
            "lead_debounce", "ttc_gate", "cutin", "lane_window", "lane_hud_smooth", "lane_vp",
            "lane_virtual", "lead_ext", "fps_cap", "lane_exist_margin", "lane_grow", "lead_hold_recheck",
            "htp_perf", "tracker", "two_tier",
        )
    }
}
