package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.marking.LaneRuntime
import com.fa26ai71.adas.marking.MarkingFrame
import com.fa26ai71.adas.marking.MarkingRuntime
import com.fa26ai71.adas.proto.depth.DepthTrack
import com.fa26ai71.adas.proto.depth.DepthTtcStage
import com.fa26ai71.adas.proto.depth.RangeInput
import com.fa26ai71.adas.teach.CropSpec
import com.fa26ai71.adas.teach.Pt
import java.util.ArrayDeque

data class PipelineOutput(
    val tracks: List<Track>,
    val lead: Track?,
    val leadHeld: Boolean,
    val lanes: List<List<Pair<Float, Float>>>,
    val ego: LaneBoundary?,
    val assessment: SafeGapAssessment,
    val speedMps: Double?,
    val speedSource: String?,
    val ttcS: Double?,
    val detMs: Double,
    val laneMs: Double,
    val totalMs: Double,
    val laneModel: String,
    val vtLabel: String? = null,
    val vtConf: Double? = null,
    val vtMs: Double = 0.0,
    val marking: MarkingFrame? = null,
    val laneEvents: FrameLaneEvents? = null,
    val markMs: Double = 0.0,
    val laneEventsMs: Double = 0.0,
    /** Count of lane results so far and t_ns of the frame the lanes in use were computed on (-1 = none yet). */
    val laneSeq: Long = 0L,
    val laneSrcTNs: Long = -1L,
    /** Per-track range / TTC of the RunConfig depth stage (same order as [tracks]); empty when range and ttc are both app. */
    val depth: List<DepthTrack> = emptyList(),
    /** False: detector skipped on this frame (app_fps_protocol_v1 amendment 1); tracks are SimpleTracker predictions. */
    val detRan: Boolean = true,
    /** HUD-only lanes (amendment 2): interpolated between lane results when lane_smooth=v2, else equal to [lanes]. */
    val hudLanes: List<List<Pair<Float, Float>>> = emptyList(),
    /** Video time (ms) of the frame the lanes in use were computed on; null without a video clock or lane result (lanes.csv). */
    val laneVideoMs: Long? = null,
    /**
     * Lanes that lead selection, the ego lane and the lane events of this frame were computed from (amendment 4, L3): equal to [lanes]
     * with lane_source=last, to [hudLanes] with lane_source=hud. The ego marks index into this list.
     */
    val decisionLanes: List<List<Pair<Float, Float>>> = emptyList(),
    /** Track ids with an active cut-in warning (amendment 5, CI; cutin=on, else empty) and the warnings that started on this frame. */
    val cutIns: List<Int> = emptyList(),
    val cutInEvents: List<CutInEvent> = emptyList(),
    /**
     * Lanes the HUD draws with lane_hud_smooth=on (amendment 5, HS): [hudLanes] through LaneHudSmoother; empty while it is off. Display
     * only: [lanes], [hudLanes], [decisionLanes] and everything derived from them are the unsmoothed ones.
     */
    val hudSmoothLanes: List<List<Pair<Float, Float>>> = emptyList(),
    /** amendment 49 (onset_gate=s9): the lead's warning onset of this frame was blocked by [S9Gate]: its level is 0 (tracks.csv, events.csv). */
    val leadOnsetBlocked: Boolean = false,
    val s9Block: S9Block? = null,
    /** amendment 59 (onset_gate=s12): the lead onset of this frame was blocked by [S12Gate] (level 0, [leadOnsetBlocked] is set too). */
    val s12Block: S12Block? = null,
    /**
     * Vanishing point of the lane VP estimator (amendment 6, VP) when this output was made, bitmap pixels; null while no lane result went
     * through the estimator (no UFLDv2s lane result yet). lanes.csv logs it as vp_x / vp_y. It is the estimate (median or fallback), also
     * with lane_vp=off.
     */
    val vpX: Float? = null,
    val vpY: Float? = null,
    /**
     * Virtual lane of this frame (amendment 6, VL; lane_virtual=on, else null): the stored / vl_cal calibration (VirtualLane.fromCalibration)
     * or, without one, the car-width corridor of the flat-road geometry, both through the VP estimate. [virtualAlpha] = how much of it the HUD
     * draws (0 = not at all, 1 = fully, in between = fading out, [VirtualFallback]); while it is above 0 the real lanes are not drawn.
     * [egoPlausible] = an ego pair survived LanePlausibility on the latest lane result (null = no result evaluated yet, or lane_virtual off).
     */
    val virtualLane: com.fa26ai71.adas.marking.VirtualLane? = null,
    val virtualAlpha: Float = 0f,
    val egoPlausible: Boolean? = null,
    /** amendment 77 (two_tier on): N* of this frame's lead ([NaiveShadow]); null when two_tier is off or there is no lead. */
    val naive: NaiveShadow.Out? = null,
)

/**
 * Display fallback of lane_virtual=on (amendment 6, VL): [update] gets the time of a frame and whether the latest lane result had a
 * plausible ego pair, and returns the alpha (0..1) of the virtual corridor. No plausible ego pair for more than [lostMs] (300 ms) shows it
 * (alpha 1); once the ego pair has been back for at least [backMs] (200 ms) without a break it fades out linearly over [fadeMs] (300 ms);
 * a loss during the fade snaps back to alpha 1, a loss while waiting for the 200 ms restarts that wait. Display only.
 */
class VirtualFallback(
    val lostMs: Long = LOST_MS,
    val backMs: Long = BACK_MS,
    val fadeMs: Long = FADE_MS,
) {
    init {
        require(lostMs >= 0 && backMs >= 0 && fadeMs > 0) { "lost $lostMs, back $backMs, fade $fadeMs" }
    }

    private var shown = false
    private var lostSince: Long? = null
    private var backSince: Long? = null
    private var fadeStart: Long? = null

    /** The corridor is on screen (alpha > 0). */
    val isShown: Boolean get() = synchronized(this) { shown }

    @Synchronized
    fun update(tMs: Long, egoPlausible: Boolean): Float {
        if (!shown) {
            if (egoPlausible) {
                lostSince = null
            } else {
                val t0 = lostSince ?: tMs.also { lostSince = it }
                if (tMs - t0 > lostMs) {
                    shown = true
                    lostSince = null
                    backSince = null
                    fadeStart = null
                }
            }
            return if (shown) 1f else 0f
        }
        if (egoPlausible) {
            val b = backSince ?: tMs.also { backSince = it }
            if (fadeStart == null && tMs - b >= backMs) fadeStart = tMs
        } else {
            backSince = null
            fadeStart = null
        }
        val fs = fadeStart ?: return 1f
        val a = 1f - (tMs - fs).toFloat() / fadeMs
        if (a <= 0f) {
            shown = false
            lostSince = null
            backSince = null
            fadeStart = null
            return 0f
        }
        return a
    }

    @Synchronized
    fun reset() {
        shown = false
        lostSince = null
        backSince = null
        fadeStart = null
    }

    companion object {
        const val LOST_MS = 300L
        const val BACK_MS = 200L
        const val FADE_MS = 300L
    }
}

/**
 * lane_source (amendment 4, L3). last = lead / ego lane / lane events use the last lane result (amendments 1-3). hud = they use the
 * lanes the HUD draws at the frame time (LaneInterpolator output with lane_smooth v2 / v3; with v1 the HUD draws the last result, so
 * both modes agree), so the boxes, the lanes on screen and the decisions come from the same picture.
 */
object LaneSource {
    const val LAST = "last"
    const val HUD = "hud"
    val MODES = setOf(LAST, HUD)

    fun decisionLanes(
        mode: String,
        last: List<List<Pair<Float, Float>>>,
        hud: List<List<Pair<Float, Float>>>,
    ): List<List<Pair<Float, Float>>> = if (mode == HUD) hud else last
}

/** One lane result: everything lane-derived comes from the same source frame [srcTNs]. */
data class LaneSnapshot(
    val seq: Long,
    val srcTNs: Long,
    val generation: Long,
    val lanes: List<List<Pair<Float, Float>>>,
    val laneMs: Double,
    val marking: MarkingFrame?,
    val markMs: Double,
    val events: FrameLaneEvents?,
    val eventsMs: Double,
    val srcVideoMs: Long? = null,
)

class AdasPipeline(
    private val yolo: ObjectDetector?,
    private var ufldRuntime: UfldLaneRuntime?,
    private var clrnetRuntime: LaneRuntime?,
    private val sizePrior: RangeSizePrior,
    private val safeGap: SafeGapRule,
    private val bumperOffsetM: Double,
    private val fyOverride: Double?,
    private val yHorizonFrac: Float,
    private var adverse: Boolean,
    private var cropTopFraction: Double = 0.17,
    private var preferClrnet: Boolean = true,
    private var demoSpeedEnabled: Boolean = false,
    private var demoSpeedKmh: Double = 0.0,
    private var vehicleTypeOn: Boolean = false,
    private var vtVoter: VehicleTypeTrackVoter? = null,
    private var markingRuntime: MarkingRuntime? = null,
    private var laneEventEngine: LaneEventEngine? = null,
    private var laneEventsOn: Boolean = true,
) {
    /** app_fps_protocol_v1 amendment 29 (extra tracker): SimpleTracker (simple, default) or ByteTrackLite (bt); [setTracker] swaps it. */
    private var tracker: ObjectTracker = SimpleTracker()
    fun setTracker(mode: String) {
        tracker = when (mode) {
            "bt" -> ByteTrackLite()
            "bt_k" -> ByteTrackLite(kalmanBox = true)
            "simple" -> SimpleTracker()
            else -> throw IllegalArgumentException("tracker $mode")
        }
        carry.clear()
    }
    /** app_fps_protocol_v1 amendment 1: detector schedule (DetSchedule.MODES) and the fixed interval of mode "fixed". */
    @Volatile var detMode = "off"
    @Volatile var detEvery = 1
    private val carry = KeyframeCarry()
    private var lastDetFrame = Long.MIN_VALUE / 2
    private var lastDetS = Double.NEGATIVE_INFINITY
    private var prevFrameS = Double.NaN
    private var prevLeadSeen = false
    private var prevLeadTtcS: Double? = null
    private var prevLeadRangeM: Double? = null
    private val leadHold = LeadHold()
    /**
     * amendment 4c (S1): lead_debounce=on runs [leadDebounce] on LeadHold's lead. [trackRangeHist] = range history per track id (same cap
     * as [rangeHist]) so a candidate track has its own app TTC for the safety bypass and the debounced lead's TTC never mixes the ranges
     * of two tracks. Both stay unused while lead_debounce is off.
     */
    @Volatile private var leadDebounceOn = false
    @Volatile private var leadDebounce = LeadDebounce()
    private val trackRangeHist = HashMap<Int, ArrayDeque<RangeSample>>()
    /**
     * amendment 5 (S1c): ttc_gate=on gates every app TTC with [TtcGate] (per track with lead_debounce, on the lead's [rangeHist] without).
     * ttc_gate=on40 (amendment_5c, S1d) additionally uses the 40 m range limit and the closing-speed bound of [TtcGate.limitClosing]
     * on the app TTC, in both paths (per track and the debounce-off lead).
     * [recentHoldLead] = LeadHold's lead id of the last [TtcGate.LEAD_RECENT_FRAMES] frames (NO_LEAD = none); [prevGateLeadId] = the
     * previous frame's lead id (the debounce-off path clears [rangeHist] when it changes). All unused while ttc_gate is off.
     */
    @Volatile private var ttcGateOn = false
    /** amendment_5c (S1d): ttc_gate value, [TtcGate.MODE_OFF] | [TtcGate.MODE_ON] | [TtcGate.MODE_ON40]; on40 = 40 m range limit + closing-speed bound. */
    @Volatile private var ttcGateMode = TtcGate.MODE_OFF
    private var prevGateLeadId: Int? = null
    private val recentHoldLead = IntArray(TtcGate.LEAD_RECENT_FRAMES) { NO_LEAD }
    private var recentHoldPos = 0
    /** amendment 5 (CI): cutin=on runs [cutInDetector] after the lead selection; unused while off. */
    @Volatile private var cutInOn = false
    private val cutInDetector = CutInDetector()
    private var kf = newSpeedFilter()
    private var forward = ForwardAccel()
    private val rangeHist = ArrayDeque<RangeSample>()
    private var frameIndex = 0L
    private var lastTNs: Long? = null
    private var lastA = 0.0
    private var accelSamples = 0
    private var lastSpeedSource: String? = null
    private var lastGpsTNs: Long? = null
    /** addendum_80d: a live camera run shows a speed only with a recent fix ([SpeedGuard]); replays keep the old behaviour. */
    @Volatile var liveSpeedGuard = false
    /** addendum_80g: this phone's back camera, live camera only; null = the A73 constant (replays). */
    @Volatile var cameraOptics: CameraOptics? = null
    private fun newSpeedFilter() = SpeedKalman(qAcc = 0.05, qBias = 0.005, rGps = 0.04)
    private fun gpsAgeS(tNs: Long): Double? = lastGpsTNs?.let { (tNs - it) / 1e9 }
    /** When true, rule/HUD use [simSpeedMps] directly; Kalman is not predicted/updated. */
    private var simActive: Boolean = false
    private var simSpeedMps: Double? = null
    private var activeLaneModel: String = "none"
    private var lastLanes: List<List<Pair<Float, Float>>> = emptyList()
    /** amendment 1d: frame-to-frame smoothing of the row-anchor student lanes (live only; the bench calls the runtimes directly) */
    @Volatile private var studentLaneSmoother = com.fa26ai71.adas.marking.LaneSmoother()
    /** amendment 2 (lane_smooth=v2): LaneSmoother hold + length smoothing, and HUD-only interpolation between lane results */
    @Volatile private var laneSmoothV2 = false
    /** amendment 4: lane_smooth=v3 (LaneSmootherV3 on the cleaner's curves, per-slot Kalman) and lane_curve=on (v1/v2 get the sampled curve) */
    @Volatile private var laneSmoothMode = "v1"
    @Volatile private var laneCurveOn = false
    /** amendment 4 (L3): lane_source last | hud, see [LaneSource] */
    @Volatile private var laneSourceMode = LaneSource.LAST
    private val studentLaneSmootherV3 = com.fa26ai71.adas.marking.LaneSmootherV3()
    /**
     * amendment 4b: lane_rowfilter=on (C1, LaneRowFilter on the decoded lanes) and lane_occlusion=on (O1, LaneOcclusion), both before the
     * cleaner in every lane_smooth mode. Boxes of O1 = [latestDetBoxes]: the detector result of the frame being processed when the
     * detector ran on it (sync lane mode), else the latest detector result (detector skipped by det_schedule, and async lane mode:
     * the lane thread has no detector result of its own frame). Written by process() only while lane_occlusion is on.
     */
    @Volatile private var laneRowFilterOn = false
    @Volatile private var laneOcclusionOn = false
    @Volatile private var latestDetBoxes: List<com.fa26ai71.adas.marking.OcclusionBox> = emptyList()
    /**
     * amendment 6 (VP): the vanishing-point estimator runs on every UFLDv2s lane result (cheap; its value goes to lanes.csv), on the cleaned
     * lanes (K33, [cleanVpStage]); lane_vp=on then filters the cleaned lanes with [lanePlausibility] once the estimate is established (5 accepted results; before that only the
     * fallback exists, which would drop good lanes). [vpEstimator] is created for the size of the bitmap that comes in. Truncation box =
     * [lastLeadBox]: the lead of the latest pipeline result, written by process() only while lane_vp is on.
     */
    @Volatile private var laneVpOn = false
    @Volatile private var vpEstimator: com.fa26ai71.adas.marking.VanishingPoint? = null
    @Volatile private var lanePlausibility = com.fa26ai71.adas.marking.LanePlausibility()
    @Volatile private var lastLeadBox: com.fa26ai71.adas.marking.OcclusionBox? = null
    /**
     * amendment 6 (VL, CAL): lane_virtual=on shows the virtual corridor through [virtualFallback] when the latest lane result has no plausible
     * ego pair ([lastEgoPlausible], written by the lane path in vpStage, null = nothing evaluated yet). [calibration] = the stored / vl_cal
     * calibration: its VP is the estimator's fixed point and its bottom points make the virtual lane; null = geometry (car width 1.8 m).
     */
    @Volatile private var laneVirtualOn = false
    @Volatile private var lastEgoPlausible: Boolean? = null
    @Volatile private var calibration: VirtualLaneCalibration.Result? = null
    private val virtualFallback = VirtualFallback()
    private val hudInterp = com.fa26ai71.adas.marking.LaneInterpolator()
    /** amendment 5 (HS): lane_hud_smooth=on draws the HUD lanes through [hudSmoother] (display only); unused while off */
    @Volatile private var laneHudSmoothOn = false
    private val hudSmoother = com.fa26ai71.adas.marking.LaneHudSmoother()
    private var laneProduceCount = 0L
    private var lastMarking: MarkingFrame? = null
    private var lastMarkMs = 0.0
    private var cachedArgb: IntArray? = null
    private var cachedArgbW = 0
    private var cachedArgbH = 0
    private var lastLaneTNs = -1L
    private var lastLaneVideoMs: Long? = null
    @Volatile private var asyncLane = false
    @Volatile private var generation = 0L
    @Volatile private var latestSnapshot: LaneSnapshot? = null
    private var lastConsumedSeq = -1L
    private var depthStage: DepthTtcStage? = null
    private var leadMode = "app"
    private var leadCx: Double? = null
    private var leadCy: Double? = null
    private var leadCamH = 1.5

    /** RunConfig lead: geo / geo_hold use GeoCorridor (cx, cy default to frame centre / y_horizon) when there is no ego lane. */
    fun setLeadGeo(mode: String, cx: Double?, cy: Double?, camH: Double) { leadMode = mode; leadCx = cx; leadCy = cy; leadCamH = camH }

    /**
     * amendment 49 / 59 RunConfig onset_gate: off (default, nothing below runs) | s9 = [S9Gate] | s12 = [S12Gate] (divided road, [roadNow]) on every
     * track + [OnlineCalib] on the lane results; a lead onset blocked by the gate keeps level 0 for that frame ([PipelineOutput.leadOnsetBlocked]).
     * S12 needs the road: replay = [setRoadTimeline] (gps_csv fixes matched once) + [onRoadVideoMs] per frame; live = [setRoadIndex] + [onRoadFix]
     * per location. Without a road match S12 never blocks.
     */
    @Volatile private var onsetGateS9 = false
    @Volatile private var onsetGateS12 = false
    private val s9Gate = S9Gate()
    private val s12Gate = S12Gate()
    private val onlineCalib = OnlineCalib()
    private val s9PrevLead = HashMap<Int, Int>()
    @Volatile private var roadNow: RoadMatch? = null
    @Volatile private var roadTimeline: RoadTimeline? = null
    @Volatile private var roadIndex: OsmRoadIndex? = null
    /** amendment 77: two_tier off (default, nothing computed) | visual = [NaiveShadow] on the lead of every frame ([PipelineOutput.naive]). */
    private var naiveShadow: NaiveShadow? = null
    fun setTwoTier(mode: String) {
        require(mode in NaiveShadow.MODES) { "two_tier $mode" }
        naiveShadow = if (mode == "off") null else NaiveShadow(sizePrior, bumperOffsetM)
    }

    /** calib.csv: null when no onset gate runs, so the online calibration is not fed. */
    fun onlineCalibSnapshot(): OnlineCalib.Snapshot? = if (onsetGateS9 || onsetGateS12) onlineCalib.snapshot() else null

    /** gps.csv: the S12 road match in force, null = none (gate off, no table, or no fix yet). */
    fun roadMatchNow(): RoadMatch? = roadNow

    fun setOnsetGate(mode: String) {
        require(mode in RunConfig.ONSET_GATES) { "onset_gate $mode" }
        onsetGateS9 = mode == "s9"
        onsetGateS12 = mode == "s12"
        resetOnsetGate()
    }
    private fun resetOnsetGate() { s9Gate.reset(); s12Gate.reset(); onlineCalib.reset(); s9PrevLead.clear(); roadNow = null; roadIndex?.reset() }

    /** S12 replay: matches of all gps_csv fixes ([OsmRoadIndex.matchAll]); null = none. */
    fun setRoadTimeline(tl: RoadTimeline?) { roadTimeline = tl; roadNow = null }

    /** S12 live: the road table that [onRoadFix] matches the location against; null = none. */
    fun setRoadIndex(index: OsmRoadIndex?) { roadIndex = index; roadNow = null; index?.reset() }

    /** S12 replay: the road match of the GPS fix nearest to this video time; call once per frame (also frames that skip inference). */
    fun onRoadVideoMs(videoMs: Double) { if (onsetGateS12) roadTimeline?.let { roadNow = it.at(videoMs) } }

    /** S12 live: one location (bearing / speed null = unknown). */
    fun onRoadFix(lat: Double, lon: Double, bearingDeg: Double?, speedMps: Double?) {
        if (onsetGateS12) roadIndex?.let { roadNow = it.match(lat, lon, bearingDeg, speedMps) }
    }

    /** RunConfig range v2m/fuc and/or ttc ls5/ekf_h; null = app estimators only (RangeSizePrior, TtcEstimator). */
    fun setDepthTtc(stage: DepthTtcStage?) { depthStage = stage; stage?.reset() }

    fun setAdverse(v: Boolean) { adverse = v }
    /** lane_smooth: true = v2 (hold 400 ms, length grows at 0.3 per result, HUD interpolation), false = v1 */
    fun setLaneSmooth(v2: Boolean): Unit = setLaneSmooth(if (v2) "v2" else "v1", false)

    /**
     * lane_smooth [mode] v1 | v2 | v3 and lane_curve [curve] (amendment 4). v3: cleaner curves -> LaneSmootherV3, output = sampled curves,
     * HUD interpolation as v2. curve on with v1 / v2: the sampled cleaner curve replaces the cleaned points before the LaneSmoother.
     * v1 / v2 with curve off are the code of amendments 1d / 2, unchanged.
     */
    fun setLaneSmooth(mode: String, curve: Boolean) {
        require(mode == "v1" || mode == "v2" || mode == "v3") { "lane_smooth $mode" }
        laneSmoothMode = mode
        laneCurveOn = curve
        laneSmoothV2 = mode != "v1"
        studentLaneSmoother = if (mode == "v2") {
            com.fa26ai71.adas.marking.LaneSmoother(holdMs = 400L, growRate = laneGrowRate)
        } else {
            com.fa26ai71.adas.marking.LaneSmoother()
        }
        studentLaneSmootherV3.reset()
        hudInterp.reset()
    }
    /** lane_source [mode] last | hud (amendment 4, L3); last = the code of amendments 1-3, unchanged. */
    fun setLaneSource(mode: String) {
        require(mode in LaneSource.MODES) { "lane_source $mode" }
        laneSourceMode = mode
    }
    /** lane_rowfilter [on] (amendment 4b, C1) and lane_occlusion [occlusion] (amendment 4b, O1); both off = the code of amendments 1-4. */
    fun setLaneRowFilter(on: Boolean) { laneRowFilterOn = on }
    fun setLaneOcclusion(on: Boolean) {
        laneOcclusionOn = on
        if (!on) latestDetBoxes = emptyList()
    }
    /**
     * lane_vp [on] (amendment 6, VP) with the plausibility constants [plausibility] (defaults = the protocol's initial values; a tuned
     * set is passed by the caller); off = the lanes of amendments 1-5, bit-identical. The VP estimator is restarted.
     */
    fun setLaneVp(on: Boolean, plausibility: com.fa26ai71.adas.marking.LanePlausibility = com.fa26ai71.adas.marking.LanePlausibility()) {
        laneVpOn = on
        lanePlausibility = plausibility
        vpEstimator = null
        lastLeadBox = null
    }
    /**
     * lane_virtual [on] (amendment 6, VL): HUD fallback to the virtual corridor, see [VirtualFallback] and [PipelineOutput.virtualLane]. It
     * needs the VP estimator and the plausibility filter, so the caller also passes `setLaneVp(true)` (VL = VP + fallback); off = unchanged.
     */
    fun setLaneVirtual(on: Boolean) {
        laneVirtualOn = on
        lastEgoPlausible = null
        virtualFallback.reset()
    }

    /** lead_ext (amendment_7 / 7b): off | p1 | p1b, see [LeadExt]; off = lead selection bit-identical to before. */
    @Volatile private var leadExtMode = LeadExt.MODE_OFF

    /** lead_hold_recheck (amendment 11, L2): on = P1 selection + LeadHold re-tests a held lead <= 40 m with the P1 extension; off = as before. */
    @Volatile private var leadHoldRecheckOn = false
    fun setLeadHoldRecheck(on: Boolean) {
        leadHoldRecheckOn = on
        leadHold.reset()
    }
    fun setLeadExt(mode: String) {
        leadExtMode = mode
        leadHold.reset()
    }
    /**
     * Stored / vl_cal calibration (amendment 6, CAL), null = geometry. With it the VP estimator returns the calibrated VP and the virtual lane
     * (display and the width rule of LanePlausibility) has the calibrated bottom points, scaled to the frame size.
     */
    fun setVirtualCalibration(cal: VirtualLaneCalibration.Result?) {
        calibration = cal
        vpEstimator = null
    }
    /** lead_debounce [on] (amendment 4c, S1); off = the code of amendments 1-4b, unchanged. */
    fun setLeadDebounce(on: Boolean, bypassTtcS: Double = LeadDebounce.BYPASS_TTC_S) {
        leadDebounceOn = on
        leadDebounce = LeadDebounce(bypassTtcS = bypassTtcS)
        trackRangeHist.clear()
    }
    /** ttc_gate [on] (amendment 5, S1c); off = the code of amendment 4d, unchanged. */
    fun setTtcGate(on: Boolean): Unit = setTtcGate(if (on) TtcGate.MODE_ON else TtcGate.MODE_OFF)
    /** ttc_gate [mode] off | on | on40 (amendment_5c, S1d); on = S1c unchanged. */
    fun setTtcGate(mode: String) {
        require(mode == TtcGate.MODE_OFF || mode == TtcGate.MODE_ON || TtcGate.isOn40(mode)) { "ttc_gate $mode" }
        ttcGateMode = mode
        ttcGateOn = mode != TtcGate.MODE_OFF
        resetTtcGateState()
    }
    private fun resetTtcGateState() {
        prevGateLeadId = null
        recentHoldLead.fill(NO_LEAD)
        recentHoldPos = 0
    }
    /** cutin [on] (amendment 5, CI); off = the code of amendment 4d / S1c, unchanged (no detector call, empty outputs). */
    fun setCutIn(on: Boolean) {
        cutInOn = on
        cutInDetector.reset()
    }
    /**
     * lane_window [window] 1 | 2 | 3 (amendment 5, SD): cells each side of the argmax in the decoder's softmax-weighted mean. The lane
     * runtimes call UfldV2Decoder.decode without a window, so this sets the decoder's process-wide default; 1 = the code before SD.
     */
    fun setLaneWindow(window: Int) {
        require(window in 1..3) { "lane_window $window" }
        com.fa26ai71.adas.marking.UfldV2Decoder.defaultWindow = window
    }
    /** lane_exist_margin [tau] (amendment 11, A1): process-wide decoder default, as lane_window; 0 = the code before A1. */
    fun setLaneExistMargin(tau: Double) {
        require(tau >= 0.0) { "lane_exist_margin $tau" }
        com.fa26ai71.adas.marking.UfldV2Decoder.defaultExistMargin = tau
    }
    /** Far-end grow rate of LaneSmoother v2 (amendment 11, A2, lane_grow): 0.3 = amendment 2; a v2 smoother is rebuilt with it. */
    @Volatile private var laneGrowRate = 0.3f
    fun setLaneGrow(rate: Double) {
        require(rate > 0.0 && rate <= 1.0) { "lane_grow $rate" }
        laneGrowRate = rate.toFloat()
        if (laneSmoothMode == "v2") setLaneSmooth(laneSmoothMode, laneCurveOn)
    }
    /** lane_hud_smooth [on] (amendment 5, HS): display-only smoothing of the drawn lanes ([PipelineOutput.hudSmoothLanes]); off = unchanged. */
    fun setLaneHudSmooth(on: Boolean) {
        laneHudSmoothOn = on
        hudSmoother.reset()
    }
    fun setCropTopFraction(v: Double) { cropTopFraction = v.coerceIn(0.0, 0.6) }
    fun setPreferClrnet(v: Boolean) { preferClrnet = v }
    fun setDemoSpeed(enabled: Boolean, kmh: Double) {
        // addendum_80d: SIM switched off -> the slider value must not stay as the speed until a fix arrives
        if (demoSpeedEnabled && !enabled) { simActive = false; simSpeedMps = null; lastSpeedSource = null }
        demoSpeedEnabled = enabled
        demoSpeedKmh = kmh.coerceIn(0.0, 130.0)
    }
    fun setVehicleTypeOn(v: Boolean) { vehicleTypeOn = v }
    fun setVehicleTypeVoter(voter: VehicleTypeTrackVoter?) {
        vtVoter = voter
        voter?.reset()
    }
    fun setLaneRuntimes(ufld: UfldLaneRuntime?, clrnet: LaneRuntime?) {
        ufldRuntime = ufld
        clrnetRuntime = clrnet
    }
    fun setMarkingRuntime(rt: MarkingRuntime?) {
        markingRuntime = rt
        lastMarking = null
        laneProduceCount = 0L
    }
    fun setLaneEventEngine(engine: LaneEventEngine?) {
        laneEventEngine = engine
        engine?.reset()
    }
    fun setLaneEventsOn(v: Boolean) { laneEventsOn = v }
    fun updateLaneCameraProfile(profile: CameraProfile) {
        laneEventEngine?.setProfile(profile)
    }
    fun lastMarkingFrame(): MarkingFrame? = lastMarking
    fun activeLaneModel(): String = activeLaneModel
    fun fusedSpeedMps(): Double? = if (simActive) simSpeedMps else kf.speed()
    fun fusedSpeedSigmaMps(): Double? =
        if (simActive) 0.0
        else kf.p00()?.let { kotlin.math.sqrt(it.coerceAtLeast(0.0)) }
    fun fusedSpeedSource(): String? = lastSpeedSource

    fun onGps(speedMps: Double, speedAcc: Double?, tNs: Long, source: String = "GPS") {
        if (demoSpeedEnabled) return
        // Real / PC GPS clears SIM bypass and drives the Kalman.
        simActive = false
        simSpeedMps = null
        val r = maxOf(speedAcc ?: 0.05, 0.05)
        val rVar = r * r
        val prev = lastTNs
        if (prev != null && kf.speed() != null) {
            val dt = (tNs - prev) / 1e9
            // live: never integrate over a pause (addendum_80d)
            if (liveSpeedGuard && dt > SpeedGuard.MAX_GPS_AGE_SHOW_S) lastA = 0.0 else if (dt > 0) kf.predict(lastA, dt)
        }
        kf.update(speedMps, rVar)
        lastTNs = tNs
        lastGpsTNs = tNs
        lastSpeedSource = source
    }

    fun onAccel(x: Float, y: Float, z: Float, tNs: Long) {
        // SIM: ignore phone (and any) accel — do not predict the Kalman.
        if (demoSpeedEnabled || simActive) return
        forward.add(x, y, z)
        accelSamples++
        val a = forward.project(x, y, z)
        if (a != null) {
            val prev = lastTNs
            if (prev != null && kf.speed() != null) {
                val dt = (tNs - prev) / 1e9
                if (SpeedGuard.predictAllowed(dt, gpsAgeS(tNs))) kf.predict(a.toDouble(), dt)
            }
            lastA = a.toDouble()
            lastTNs = tNs
        }
    }

    fun setSimSpeed(kmh: Double, tNs: Long) {
        // Bypass Kalman entirely: slider value is the single source of truth (sigma 0).
        simActive = true
        simSpeedMps = kmh.coerceIn(0.0, 130.0) / 3.6
        lastTNs = tNs
        lastSpeedSource = "SIM"
    }

    fun process(
        bitmap: Bitmap,
        tNs: Long,
        runLane: Boolean,
        videoMs: Long? = null,
    ): PipelineOutput {
        if (demoSpeedEnabled) {
            setSimSpeed(demoSpeedKmh, tNs)
        }
        val t0 = System.nanoTime()
        val tMs = tNs / 1_000_000L
        val tS = videoMs?.let { it / 1000.0 } ?: (tNs / 1e9)
        val frameDtS = if (prevFrameS.isNaN()) 0.0 else (tS - prevFrameS).coerceIn(0.0, 1.0)
        prevFrameS = tS
        val runDet = DetSchedule.run(frameIndex, lastDetFrame,
            DetSchedule.interval(detMode, detEvery, prevLeadSeen, prevLeadTtcS, prevLeadRangeM)) ||
            (detMode == "adaptive" && DetSchedule.leadGapForces(prevLeadSeen, tS, lastDetS, frameDtS))
        val det = (if (runDet) yolo?.detect(bitmap) else null)
            ?: YoloResult(emptyList(), 0.0, LetterboxMeta(320, 1f, 0f, 0f, bitmap.width, bitmap.height))
        // amendment 4b (O1): the detector result of this frame, kept for the lane model (this call's, or the async lane thread's next)
        if (runDet && laneOcclusionOn) {
            latestDetBoxes = det.boxes.map {
                com.fa26ai71.adas.marking.OcclusionBox(it.x1, it.y1, it.x2, it.y2, it.score, it.className)
            }
        }
        val fy = RangeSizePrior.fyForFrameWidth(bitmap.width, fyOverride ?: cameraOptics?.fyFor(bitmap.width, bitmap.height))
        val ranged = det.boxes.map { box ->
            val usable = RangeLeadFilter.usableForRangeLead(box, bitmap.height)
            val est = if (usable) {
                sizePrior.estimate(box.className, box.h.toDouble(), fy, bumperOffsetM)
            } else {
                null
            }
            Triple(box, est, !usable)
        }
        // skipped detector: predicted boxes, range / TTC carried from the last real detection (never fed to the filters)
        val carried = if (runDet) null else carry.apply(tracker.predict())
        var tracks = carried?.first ?: PerfStages.time("tracker") { tracker.update(ranged.map { it.first }) }.map { tr ->
            val match = ranged.firstOrNull { it.first === tr.box ||
                (it.first.classId == tr.box.classId &&
                    kotlin.math.abs(it.first.cx - tr.box.cx) < 1f) }
            val est = match?.second
            val decorative = match?.third ?: false
            if (est != null) {
                tr.copy(rangeM = est.rangeM, rangeSigmaM = est.sigmaM, decorative = decorative)
            } else {
                tr.copy(rangeM = null, rangeSigmaM = null, decorative = decorative)
            }
        }
        val stage = depthStage
        val depth = if (stage == null) emptyList() else carried?.second ?: PerfStages.time("depth_ttc") {
            stage.apply(
                tracks.map { RangeInput(it.id, it.box.className, it.box.x1.toDouble(), it.box.y1.toDouble(), it.box.x2.toDouble(), it.box.y2.toDouble()) },
                bitmap.width, bitmap.height, fy, videoMs?.let { it / 1000.0 } ?: (tNs / 1e9),
            )
        }
        val stageRange = stage != null && stage.rangeMode != "app"
        if (stageRange && carried == null) tracks = tracks.mapIndexed { i, tr -> tr.copy(rangeM = depth[i].rangeM, rangeSigmaM = null) }
        var laneMs = 0.0
        var markMs = 0.0
        var laneEventsMs = 0.0
        var lanes: List<List<Pair<Float, Float>>> = emptyList()
        var laneEvents: FrameLaneEvents? = null
        var marking = lastMarking
        var laneSeq = laneProduceCount
        var laneSrcTNs = lastLaneTNs
        var laneVideoMs: Long? = lastLaneVideoMs
        if (asyncLane) {
            // async: lanes, marking and lane events all come from the same snapshot, computed on the lane thread
            val snap = latestSnapshot
            if (snap != null && snap.generation == generation) {
                lanes = snap.lanes
                marking = snap.marking
                markMs = snap.markMs
                laneSeq = snap.seq
                laneSrcTNs = snap.srcTNs
                laneVideoMs = snap.srcVideoMs
                val fresh = snap.seq != lastConsumedSeq
                lastConsumedSeq = snap.seq
                if (fresh) {
                    laneMs = snap.laneMs
                    hudInterp.push(lanes, tMs)
                }
                // events fire once per lane result; later frames keep the held state only
                laneEvents = snap.events?.let { if (fresh) it else it.copy(events = emptyList()) }
                laneEventsMs = if (fresh) snap.eventsMs else 0.0
            } else {
                laneSeq = 0L
                laneSrcTNs = -1L
                laneVideoMs = null
                marking = null
            }
        } else if (runLane) {
            val r = runLaneModel(bitmap, tMs)
            lanes = r.first
            hudInterp.push(lanes, tMs)
            laneMs = r.second
            markMs = r.third
            lastLaneTNs = tNs
            lastLaneVideoMs = videoMs
            laneSeq = laneProduceCount
            laneSrcTNs = tNs
            laneVideoMs = videoMs
            marking = lastMarking
        } else {
            lanes = lastLanes
            markMs = lastMarkMs
        }
        // amendment 4 (L3): HUD lanes at this frame time; lane_source=hud makes lead / ego / lane events use them (default: last result)
        val hud = if (laneSmoothV2) hudInterp.at(tMs) else lanes
        // amendment 5 (HS): what the HUD draws; the decisions below keep using [hud] / [lanes]
        val hudSmooth: List<List<Pair<Float, Float>>> = if (laneHudSmoothOn) {
            val hc = CropSpec(bitmap.width, bitmap.height, cropTopFraction)
            hudSmoother.smooth(hud, tMs, bitmap.width.toFloat(), hc.top.toFloat(), (hc.bottom - hc.top).toFloat())
        } else {
            emptyList()
        }
        val decisionLanes = LaneSource.decisionLanes(laneSourceMode, lanes, hud)
        // async lane events come from the lane thread's snapshot (once per result); with lane_source=hud they are computed here per
        // frame from the HUD lanes, and produceLane leaves the engine alone
        if ((!asyncLane || laneSourceMode == LaneSource.HUD) && laneEventsOn) {
            val eng = laneEventEngine
            if (eng != null) {
                val pts = decisionLanes.map { ln -> ln.map { (x, y) -> Pt(x.toDouble(), y.toDouble()) } }
                val mk = if (asyncLane) marking else lastMarking
                val le = eng.update(
                    tNs = tNs,
                    lanes = pts,
                    imageW = bitmap.width,
                    imageH = bitmap.height,
                    markingLeft = mk?.left?.voted,
                    markingRight = mk?.right?.voted,
                )
                laneEvents = le
                laneEventsMs = le.ms
            }
        }
        // amendment_7 (lead_ext): P1 extends the ego lane toward (W/2, y_horizon*H) for candidates <= 40 m; P1b also in LeadHold + lanes >= 5 points
        val extMode = leadExtMode
        // amendment 11 (L2, lead_hold_recheck=on): P1 in the selection + the P1 extension in LeadHold (no 5-point rule)
        val recheck = leadHoldRecheckOn
        val leadExt = if (extMode == LeadExt.MODE_OFF && !recheck) null else LeadExt(bitmap.width / 2f, yHorizonFrac * bitmap.height)
        val holdExt = if (extMode == LeadExt.MODE_P1B || recheck) leadExt else null
        val ego = LeadSelector.egoLaneFromUfld(
            decisionLanes, bitmap.width, bitmap.height, if (extMode == LeadExt.MODE_P1B) LeadExt.P1B_MIN_LANE_POINTS else 2,
        )
        val geo = if (leadMode == "app") null else GeoCorridor(
            (leadCx ?: bitmap.width / 2.0).toFloat(), (leadCy ?: (yHorizonFrac * bitmap.height).toDouble()).toFloat(), leadCamH.toFloat(),
        )
        // amendment 4c (S1): per-track range history (detector frames only, as rangeHist), pruned to the tracks of this frame
        val debounceOn = leadDebounceOn
        if (debounceOn) {
            if (runDet) {
                for (tr in tracks) {
                    val r = tr.rangeM ?: continue
                    val h = trackRangeHist.getOrPut(tr.id) { ArrayDeque() }
                    h.addLast(RangeSample(tNs, r))
                    while (h.size > 120) h.removeFirst()
                }
            }
            val ids = tracks.mapTo(HashSet()) { it.id }
            trackRangeHist.keys.retainAll(ids)
        }
        val selected = LeadSelector.select(tracks, ego, bitmap.width, bitmap.height, yHorizonFrac, geo = geo, ext = leadExt)
        val hold = if (leadMode == "geo_hold" && geo != null && ego == null) {
            // release a held lead once it is clearly out of the ego corridor (1.5 x half lane width)
            leadHold.update(selected, tracks, tNs, ego, relationOf = { t ->
                geo.lateralM(t)?.let { if (kotlin.math.abs(it) > 1.5f * geo.halfWidthM) "ADJACENT" else null }
            }, ext = holdExt)
        } else {
            leadHold.update(selected, tracks, tNs, ego, ext = holdExt)
        }
        var lead = hold.lead
        var leadHeld = hold.isHeld
        // TTC of any track of this frame: the depth stage's when ttc is not app, else the app estimator on the track's own range history
        val stageTtc = stage != null && stage.ttcMode != "app"
        // amendment 5 (S1c): LeadHold's lead of the last frames, for the debounced lead that is not the candidate (see TtcGate)
        val gateOn = ttcGateOn
        val gateMode = ttcGateMode
        // amendment_12 C1 (on40e): fused ego speed of this frame for the ego-relative closing bound (read-only Kalman state)
        val gateEgoMps = if (gateMode == TtcGate.MODE_ON40E) fusedSpeedMps() else null
        if (gateOn) {
            recentHoldLead[recentHoldPos] = hold.lead?.id ?: NO_LEAD
            recentHoldPos = (recentHoldPos + 1) % recentHoldLead.size
        }
        val trackTtc: (Int) -> Double? = { id ->
            if (gateOn && !TtcGate.gate(trackRangeHist[id]?.toList().orEmpty(), tNs, gateMode)) null
            else if (stageTtc) depth.firstOrNull { it.trackId == id }?.ttcS
            else trackRangeHist[id]?.let { hq ->
                val hl = hq.toList()
                // on40 (amendment_5c): a TTC implying a closing speed above TtcGate.MAX_CLOSING_MPS is dropped; other modes unchanged
                TtcGate.limitClosing(hl, TtcEstimator.ttc(hl, tNs), gateMode, gateEgoMps)
            }
        }
        if (debounceOn) {
            // amendment 4c (S1): LeadHold's lead is the candidate; display, tracks.csv, events and TTC follow the debounced lead
            val cand = hold.lead
            val id = leadDebounce.update(cand?.id, cand?.let { trackTtc(it.id) }, tracks.mapTo(HashSet()) { it.id })
            lead = if (id == null) null else if (cand?.id == id) cand else tracks.firstOrNull { it.id == id }
            leadHeld = hold.isHeld && lead?.id != null && lead?.id == cand?.id
        }
        var vtLabel: String? = null
        var vtConf: Double? = null
        var vtMs = 0.0
        val voter = vtVoter
        if (runDet && vehicleTypeOn && voter != null && lead != null && !lead.decorative) {
            val vt0 = System.nanoTime()
            val decision = voter.updateLead(
                bitmap,
                lead.id.toString(),
                lead.box.className,
                lead.box.x1.toDouble(),
                lead.box.y1.toDouble(),
                lead.box.x2.toDouble(),
                lead.box.y2.toDouble(),
            )
            vtMs = (System.nanoTime() - vt0) / 1e6
            if (decision != null) {
                vtLabel = decision.label
                vtConf = decision.confidence
            }
            val typePair = if (decision != null) decision.label to decision.confidence else null
            val est = sizePrior.estimateWithType(
                className = lead.box.className,
                boxHeightPx = lead.box.h.toDouble(),
                fy = fy,
                vehicleType = typePair,
                bumperOffsetM = bumperOffsetM,
                boxX1 = lead.box.x1.toDouble(),
                boxY1 = lead.box.y1.toDouble(),
                boxX2 = lead.box.x2.toDouble(),
                boxY2 = lead.box.y2.toDouble(),
                imageW = bitmap.width,
                imageH = bitmap.height,
            )
            lead = lead.copy(
                rangeM = if (stageRange) lead.rangeM else est?.rangeM,
                rangeSigmaM = if (stageRange) lead.rangeSigmaM else est?.sigmaM,
                vehicleTypeLabel = vtLabel,
                vehicleTypeConf = vtConf,
            )
            tracks = tracks.map { if (it.id == lead!!.id) lead!! else it }
        }
        // amendment 77 (two_tier): N* = the NAIVE range / TTC / level on this lead (no effect on anything below; null when off)
        val naive = naiveShadow?.update(
            lead, runDet, tNs, fy, bitmap.width, bitmap.height, if (vtLabel != null && vtConf != null) vtLabel to vtConf else null,
        )
        if (gateOn) {
            // debounce off: rangeHist is the lead's history, so it must not carry the ranges of the previous lead track
            if (!debounceOn && lead?.id != prevGateLeadId) rangeHist.clear()
            prevGateLeadId = lead?.id
        }
        if (runDet && lead?.rangeM != null) {
            rangeHist.addLast(RangeSample(tNs, lead.rangeM))
            while (rangeHist.size > 120) rangeHist.removeFirst()
        }
        val speed = fusedSpeedMps().let { if (liveSpeedGuard && !simActive) SpeedGuard.liveSpeed(it, gpsAgeS(tNs)) else it }
        val speedSigma = fusedSpeedSigmaMps()
        val assess = safeGap.assess(
            rangeM = lead?.rangeM,
            rangeSigmaM = lead?.rangeSigmaM,
            speedMps = speed,
            speedSigmaMps = speedSigma,
            adverse = adverse,
            k = 0.0,
        )
        val ttc = if (stage != null && stage.ttcMode != "app") {
            // amendment_6d (F23): ttc_gate=on40 also on the depth-stage TTC: null when the lead is farther than 40 m or the TTC implies a
            // closing speed above TtcGate.MAX_CLOSING_MPS (oncoming traffic beyond the median near the vanishing point); other modes unchanged
            lead?.let { l ->
                val s = depth.firstOrNull { it.trackId == l.id }?.ttcS
                if (TtcGate.isOn40(gateMode) && s != null) TtcGate.stageGate(l.rangeM, s, gateMode, gateEgoMps) else s
            }
        } else if (debounceOn) {
            // ttc_gate=on: a debounced lead that is not the candidate must have been LeadHold's lead within the last 3 frames
            lead?.let { l -> if (gateOn && l.id !in recentHoldLead) null else trackTtc(l.id) }
        } else {
            val h = rangeHist.toList()
            if (gateOn && !TtcGate.gate(h, tNs, gateMode)) null else TtcGate.limitClosing(h, TtcEstimator.ttc(h, tNs), gateMode, gateEgoMps)
        }
        // amendment 49 (onset_gate=s9) / 59 (s12): every track feeds the gate; the lead's new warning onset may be blocked (level 0 for this frame)
        var leadOnsetBlocked = false
        var s9Block: S9Block? = null
        var s12Block: S12Block? = null
        if (onsetGateS9 || onsetGateS12) {
            val fcx = onlineCalib.cx ?: leadCx ?: (bitmap.width / 2.0)
            val fv0 = onlineCalib.v0 ?: leadCy ?: (yHorizonFrac * bitmap.height).toDouble()
            val fh = onlineCalib.camH ?: leadCamH
            for (tr in tracks) {
                val dy = tr.box.bottomY - fv0
                val xm = if (dy > 2.0) (tr.box.bottomCenterX - fcx) * fh / dy else null
                if (onsetGateS9) s9Gate.observe(tr.id, tS, tr.rangeM, xm) else s12Gate.observe(tr.id, tS, tr.rangeM, xm)
            }
            val leadId = lead?.id
            val leadIdx = if (leadId == null) -1 else tracks.indexOfFirst { it.id == leadId }
            if (leadId != null && leadIdx >= 0) {
                val raw = WarningEvents.leadLevel(true, stageTtc, depth.getOrNull(leadIdx)?.level, ttc, stageGated = TtcGate.isOn40(gateMode))
                if (raw >= 1 && (s9PrevLead[leadId] ?: 0) == 0) {
                    if (onsetGateS9) {
                        if (s9Gate.blockOnset(leadId, tS, speed)) { leadOnsetBlocked = true; s9Block = s9Gate.lastBlock }
                    } else {
                        val road = roadNow     // null = no GPS position / no road table: not divided, nothing is blocked
                        if (s12Gate.blockOnset(leadId, tS, speed, road?.divided ?: false, road?.wayId ?: -1L)) {
                            leadOnsetBlocked = true; s12Block = s12Gate.lastBlock
                        }
                    }
                }
                s9PrevLead[leadId] = if (leadOnsetBlocked) 0 else raw
            }
        }
        if (runDet) {
            carry.remember(tracks, depth)
            lastDetFrame = frameIndex
            lastDetS = tS
        }
        // amendment 5 (CI): cut-in warning after the lead selection. Range / ttc are the values tracks.csv logs for the track (the app TTC only
        // exists for the lead, so a non-lead track has a ttc only with a depth-stage TTC); predicted boxes and skipped detector frames give no sample.
        var cutIns: List<Int> = emptyList()
        var cutInEvents: List<CutInEvent> = emptyList()
        if (cutInOn) {
            val cf = cutInDetector.update(
                tS, ego,
                tracks.filter { !it.decorative && it.box.className in CutInDetector.CLASSES }.map { tr ->
                    CutInTrack(
                        tr.id, tr.box.bottomCenterX, tr.box.bottomY, tr.rangeM,
                        if (stageTtc) depth.firstOrNull { it.trackId == tr.id }?.ttcS else null,
                        sampled = runDet && !tr.predicted,
                    )
                },
                lead?.id,
            )
            cutIns = cf.ids
            cutInEvents = cf.started
        }
        prevLeadSeen = lead != null
        prevLeadTtcS = ttc
        prevLeadRangeM = lead?.rangeM
        // amendment 6 (VP): the lead of this result is the truncation box of the next lane result
        if (laneVpOn) {
            lastLeadBox = lead?.box?.let { com.fa26ai71.adas.marking.OcclusionBox(it.x1, it.y1, it.x2, it.y2, it.score, it.className) }
        }
        val vpNow = vpEstimator?.vp()
        // amendment 6 (VL): the virtual corridor and its alpha of this frame (display only; nothing above reads them)
        var virtualLane: com.fa26ai71.adas.marking.VirtualLane? = null
        var virtualAlpha = 0f
        val egoOk = lastEgoPlausible
        if (laneVirtualOn) {
            if (egoOk != null) virtualAlpha = virtualFallback.update(tMs, egoOk)
            val w = bitmap.width
            val h = bitmap.height
            val vpShown = vpNow
                ?: calibration?.scaledTo(w, h)?.vp
                ?: com.fa26ai71.adas.marking.VpPoint(w / 2f, com.fa26ai71.adas.marking.VanishingPoint.DEFAULT_FALLBACK_HORIZON_FRAC * h)
            virtualLane = runCatching { virtualFor(vpShown, w, h) }.getOrNull()
        }
        frameIndex++
        val totalMs = (System.nanoTime() - t0) / 1e6
        val src = when {
            speed == null -> null
            simActive || demoSpeedEnabled || lastSpeedSource == "SIM" -> "SIM"
            else -> lastSpeedSource ?: "GPS"
        }
        return PipelineOutput(
            tracks, lead, leadHeld, lanes, ego, assess, speed, src, ttc,
            det.inferMs, laneMs, totalMs, activeLaneModel,
            vtLabel, vtConf, vtMs,
            marking = marking,
            laneEvents = laneEvents,
            markMs = markMs,
            laneEventsMs = laneEventsMs,
            laneSeq = laneSeq,
            laneSrcTNs = laneSrcTNs,
            depth = depth,
            detRan = runDet,
            hudLanes = hud,
            laneVideoMs = laneVideoMs,
            decisionLanes = decisionLanes,
            cutIns = cutIns,
            cutInEvents = cutInEvents,
            hudSmoothLanes = hudSmooth,
            vpX = vpNow?.x,
            vpY = vpNow?.y,
            virtualLane = virtualLane,
            virtualAlpha = virtualAlpha,
            egoPlausible = if (laneVirtualOn) egoOk else null,
            leadOnsetBlocked = leadOnsetBlocked,
            s9Block = s9Block,
            s12Block = s12Block,
            naive = naive,
        )
    }

    /**
     * amendment 6 (VP, K33): the cleaned lanes of a result, [lanes] = decoded lanes after lane_rowfilter / lane_occlusion, through
     * [LaneCleaner.cleanImage] (scale [sx] / [sy], offset [x0] / [y0]) and then [vpStage]; the LaneSmoother comes after. Order of the lane
     * path: decode -> row filter -> occlusion -> cleaner -> VP estimator + LanePlausibility -> smoother -> HUD interpolator.
     * Why after the cleaner (coordinate frames): the vanishing point, the virtual lane, the lead box and the image size w x h of [vpStage]
     * are all image pixels, and the cleaner is the step that fixes the frame and the form of the lanes: it scales them to the CULane frame
     * (sx / sy, x0 / y0), fits them, and returns smooth image-pixel lanes, the ones the smoother, the HUD and the decisions use. The
     * estimator and the filter must see exactly those lanes. K30 ran them on the decoded lanes before the cleaner; the amendment 6 report
     * (docs/reports/app/lane_stability_methods.md, "Amendment 6") attributes the VP estimate at y 564 on 1920 x 1080 and the dropped ego
     * lanes (G3 0.914 -> 0.04-0.25 on minutes 0-5) to that order, and measured a VP estimate of (1040, 568) with this one. With lane_vp=off
     * the lanes are the cleaner's output, bit-identical to amendments 1-5 (the estimator only logs).
     */
    internal fun cleanVpStage(
        lanes: List<List<Pair<Float, Float>>>,
        w: Int,
        h: Int,
        sx: Double,
        sy: Double,
        x0: Double,
        y0: Double,
    ): List<List<Pair<Float, Float>>> =
        vpStage(com.fa26ai71.adas.marking.LaneCleaner.cleanImage(lanes, sx, sy, x0, y0), w, h)

    /**
     * [cleanVpStage] for the curve paths (lane_smooth=v3, lane_curve=on): the estimator and the filter see the cleaner's curves sampled every
     * 10 px ([LaneCurve.sample]), the filtered result is mapped back to curves: a dropped lane drops its curve, a lane cut at the lead box
     * keeps its curve with [LaneCurve.yMin] / [LaneCurve.yMax] set to the extent of the kept points. When nothing was dropped or cut (also with
     * lane_vp=off) the cleaner's curves are returned as they are.
     */
    internal fun cleanCurvesVpStage(
        lanes: List<List<Pair<Float, Float>>>,
        w: Int,
        h: Int,
        sx: Double,
        sy: Double,
        x0: Double,
        y0: Double,
    ): List<com.fa26ai71.adas.marking.LaneCurve> {
        val curves = com.fa26ai71.adas.marking.LaneCleaner.cleanImageCurves(lanes, sx, sy, x0, y0)
        val sampled = curves.map { it.sample() }
        val kept = vpStage(sampled, w, h)
        if (kept.size == sampled.size && kept.indices.all { kept[it] == sampled[it] }) return curves
        val out = ArrayList<com.fa26ai71.adas.marking.LaneCurve>(kept.size)
        var o = 0
        for (j in sampled.indices) {
            if (o >= kept.size) break
            val k = kept[o]
            val s = sampled[j]
            // LanePlausibility keeps the order and the points of a lane; a lane cut at the lead box keeps a part of them
            if (k.isNotEmpty() && k.all { it in s }) {
                out.add(if (k.size == s.size) curves[j] else curves[j].copy(yMin = k.minOf { it.second }.toDouble(), yMax = k.maxOf { it.second }.toDouble()))
                o++
            }
        }
        return out
    }

    /** The vanishing point estimate of the lane path, null while no UFLDv2s lane result went through it (tests, logging). */
    internal fun vpEstimate(): com.fa26ai71.adas.marking.VpPoint? = vpEstimator?.vp()

    /** The VP estimate is a measurement (>= 5 accepted results or a calibration), not the fallback. */
    internal fun vpEstablished(): Boolean = vpEstimator?.isEstablished() == true

    /**
     * amendment 6 (VP): [lanes] are the CLEANED lanes (image pixels, see [cleanVpStage]). The estimator is fed the
     * ego pair of these lanes (nearest per side at y_ref = 0.85 H) whatever lane_vp says, so the logged VP does not depend on the filter.
     * With lane_vp=on and an established estimate the lanes go through [LanePlausibility] with the virtual lane of the car-width corridor
     * (camera height of the lead geometry, fy of the range code path = RangeSizePrior.fyForFrameWidth); before that, and with lane_vp=off,
     * they are returned as they are. With a calibration ([setVirtualCalibration], amendment 6 CAL) the estimator's VP is the calibrated one and
     * the virtual lane is the calibrated corridor (so the width rule compares the ego width with the calibrated one). With lane_virtual=on
     * the result also sets [lastEgoPlausible]: both sides of the ego pair exist in the lanes that leave this stage. The virtual-lane
     * fallback (VL, K31) therefore uses the same estimator and the same cleaned lanes.
     */
    private fun vpStage(
        lanes: List<List<Pair<Float, Float>>>,
        w: Int,
        h: Int,
    ): List<List<Pair<Float, Float>>> {
        val est = vpEstimator?.takeIf { it.imageW == w && it.imageH == h } ?: newVpEstimator(w, h).also { vpEstimator = it }
        val yRef = com.fa26ai71.adas.marking.LanePlausibility.Y_REF_FRAC * h
        val (egoL, egoR) = com.fa26ai71.adas.marking.LanePlausibility.egoPair(lanes, w.toFloat(), yRef)
        est.update(egoL, egoR)
        var out = lanes
        if (laneVpOn && est.isEstablished()) {
            val vp = est.vp()
            out = lanePlausibility.apply(lanes, vp, virtualFor(vp, w, h), lastLeadBox).lanes
        }
        if (laneVirtualOn) {
            // amendment 6 (VL): did an ego pair survive the filter (or exist, while the filter is not active yet)
            val (kl, kr) = com.fa26ai71.adas.marking.LanePlausibility.egoPair(out, w.toFloat(), yRef)
            lastEgoPlausible = kl != null && kr != null
        }
        return out
    }

    /** VP estimator of a [w] x [h] frame; with a calibration its VP is the fixed point (amendment 6, CAL). */
    private fun newVpEstimator(w: Int, h: Int): com.fa26ai71.adas.marking.VanishingPoint =
        com.fa26ai71.adas.marking.VanishingPoint(w, h).also { e ->
            calibration?.scaledTo(w, h)?.let { e.setFixed(it.vpX, it.vpY) }
        }

    /**
     * The virtual lane of a [w] x [h] frame through [vp]: the calibration's bottom points when there is one (VirtualLane.fromCalibration),
     * else the car-width corridor of the flat-road geometry (camera height of the lead geometry, fy of the range code path).
     */
    private fun virtualFor(vp: com.fa26ai71.adas.marking.VpPoint, w: Int, h: Int): com.fa26ai71.adas.marking.VirtualLane {
        val cal = calibration?.scaledTo(w, h)
        if (cal != null) return com.fa26ai71.adas.marking.VirtualLane.fromCalibration(vp, cal.xLeft, cal.xRight, w, h)
        return com.fa26ai71.adas.marking.VirtualLane.fromGeometry(
            vp, w, h, camH = leadCamH.toFloat(), fy = RangeSizePrior.fyForFrameWidth(w, fyOverride ?: cameraOptics?.fyFor(w, h)).toFloat(),
        )
    }

    /** Lane model + marking (every 3rd lane result) on [bitmap]; returns lanes, lane ms, marking ms. */
    private fun runLaneModel(bitmap: Bitmap, tMs: Long): Triple<List<List<Pair<Float, Float>>>, Double, Double> {
        val crop = CropSpec(bitmap.width, bitmap.height, cropTopFraction)
        val rect = Rect(0, crop.top, bitmap.width, crop.bottom)
        val useClr = preferClrnet && clrnetRuntime != null
        var lanes: List<List<Pair<Float, Float>>> = emptyList()
        val lt0 = System.nanoTime()
        if (useClr) {
            activeLaneModel = if (clrnetRuntime is com.fa26ai71.adas.marking.ClrnetLaneRuntime) "CLRNet" else "UFLDv2s"
            lanes = clrnetRuntime!!.run(bitmap, rect).map { ln ->
                ln.map { p -> p.x.toFloat() to p.y.toFloat() }
            }
        } else if (ufldRuntime != null) {
            activeLaneModel = "UFLD"
            val res = ufldRuntime!!.run(bitmap, rect, 0)
            lanes = res.lanes.map { ln -> ln.map { p -> p.x.toFloat() to p.y.toFloat() } }
        } else if (clrnetRuntime != null) {
            activeLaneModel = if (clrnetRuntime is com.fa26ai71.adas.marking.ClrnetLaneRuntime) "CLRNet" else "UFLDv2s"
            lanes = clrnetRuntime!!.run(bitmap, rect).map { ln ->
                ln.map { p -> p.x.toFloat() to p.y.toFloat() }
            }
        } else {
            activeLaneModel = "none"
        }
        if (activeLaneModel == "UFLDv2s") {
            // amendment 1d: robust smooth fit per lane (drops the bars onto the next line), then smooth frame to frame;
            // lanes are image pixels = crop origin + CULane 1640x590 scaled to the crop
            val sx = rect.width() / 1640.0
            val sy = rect.height() / 590.0
            // amendment 4b: row-continuity filter (C1), then occlusion by the detector boxes (O1), before the cleaner in every mode
            if (laneRowFilterOn) {
                lanes = com.fa26ai71.adas.marking.LaneRowFilter.filter(
                    lanes, bitmap.width.toFloat() / com.fa26ai71.adas.marking.LaneRowFilter.DEFAULT_GRID,
                )
            }
            if (laneOcclusionOn) lanes = com.fa26ai71.adas.marking.LaneOcclusion.apply(lanes, latestDetBoxes)
            // amendment 6 (K33): the VP estimator and the lane_vp filter run on the CLEANED lanes (cleaner -> vpStage -> smoother)
            if (laneSmoothMode == "v3") {
                // amendment 4 (L2): the cleaner's curves are tracked per slot; output = the filtered curves sampled every 10 px
                val curves = cleanCurvesVpStage(lanes, bitmap.width, bitmap.height, sx, sy, rect.left.toDouble(), rect.top.toDouble())
                lanes = studentLaneSmootherV3.smooth(curves, tMs, bitmap.width.toFloat(), rect.top.toFloat(), rect.height().toFloat())
            } else {
                lanes = if (laneCurveOn) {
                    // amendment 4 (L1): the cleaner's quadratic sampled every 10 px instead of the cleaned points
                    cleanCurvesVpStage(lanes, bitmap.width, bitmap.height, sx, sy, rect.left.toDouble(), rect.top.toDouble())
                        .map { it.sample() }
                } else {
                    cleanVpStage(lanes, bitmap.width, bitmap.height, sx, sy, rect.left.toDouble(), rect.top.toDouble())
                }
                lanes = studentLaneSmoother.smooth(lanes, tMs)
            }
        }
        val laneMs = (System.nanoTime() - lt0) / 1e6
        clrnetRuntime?.takeIf { activeLaneModel == "CLRNet" || activeLaneModel == "UFLDv2s" }?.let {
            PerfStages.record("lane_pre", it.lastPreMs)
            PerfStages.record("lane_infer", it.lastInferMs)
            PerfStages.record("lane_decode", it.lastDecodeMs)
        }
        lastLanes = lanes
        if (onsetGateS9 || onsetGateS12) {
            // amendment 49: lane result (as lanes.csv logs it) + the VP estimate of this frame feed the online camera calibration
            val vp = vpEstimator?.vp()
            onlineCalib.observe(lanes, vp?.x, vp?.y, bitmap.width, bitmap.height, cropTopFraction)
        }
        laneProduceCount++
        if (laneProduceCount <= 3L) {
            Log.i(
                "AdasProto",
                "lane model=$activeLaneModel cropTop=${crop.top} cropH=${crop.cropHeight} nLanes=${lanes.size}",
            )
        }
        val markMs: Double
        val mkRt = markingRuntime
        if (mkRt != null && laneEventsOn && (laneProduceCount - 1L) % 3L == 0L) {
            val argb = pixelsOf(bitmap)
            val pts = lanes.map { ln -> ln.map { (x, y) -> Pt(x.toDouble(), y.toDouble()) } }
            val mk = mkRt.process(argb, bitmap.width, bitmap.height, pts)
            lastMarking = mk
            lastMarkMs = mk.ms
            markMs = mk.ms
        } else {
            markMs = lastMarkMs
        }
        return Triple(lanes, laneMs, markMs)
    }

    /**
     * Async lane (phone_lane_fps_protocol_v1): runs on the lane thread only. Lane model, marking (pixels of this same
     * bitmap) and one LaneEventEngine update with this frame's [tNs]; publishes one consistent snapshot.
     * A snapshot started before [clear] is dropped (generation).
     */
    fun produceLane(bitmap: Bitmap, tNs: Long, videoMs: Long? = null) {
        val gen = generation
        val (lanes, laneMs, markMs) = runLaneModel(bitmap, tNs / 1_000_000L)
        var events: FrameLaneEvents? = null
        var eventsMs = 0.0
        val eng = laneEventEngine
        if (laneEventsOn && eng != null && laneSourceMode != LaneSource.HUD) {
            val mk = lastMarking
            events = eng.update(
                tNs = tNs,
                lanes = lanes.map { ln -> ln.map { (x, y) -> Pt(x.toDouble(), y.toDouble()) } },
                imageW = bitmap.width,
                imageH = bitmap.height,
                markingLeft = mk?.left?.voted,
                markingRight = mk?.right?.voted,
            )
            eventsMs = events.ms
        }
        if (gen != generation) return
        latestSnapshot = LaneSnapshot(
            seq = laneProduceCount, srcTNs = tNs, generation = gen, lanes = lanes, laneMs = laneMs,
            marking = lastMarking, markMs = markMs, events = events, eventsMs = eventsMs, srcVideoMs = videoMs,
        )
    }

    fun setAsyncLane(v: Boolean) { asyncLane = v }

    fun clear() {
        generation++
        latestSnapshot = null
        lastConsumedSeq = -1L
        lastLaneTNs = -1L
        lastLaneVideoMs = null
        tracker.clear()
        carry.clear()
        lastDetFrame = Long.MIN_VALUE / 2
        lastDetS = Double.NEGATIVE_INFINITY; prevFrameS = Double.NaN
        prevLeadSeen = false; prevLeadTtcS = null; prevLeadRangeM = null
        leadHold.reset()
        leadDebounce.reset()
        trackRangeHist.clear()
        resetTtcGateState()
        cutInDetector.reset()
        depthStage?.reset()
        rangeHist.clear()
        lastLanes = emptyList()
        latestDetBoxes = emptyList()
        vpEstimator = null
        resetOnsetGate()
        lastLeadBox = null
        lastEgoPlausible = null
        virtualFallback.reset()
        studentLaneSmoother.reset()
        studentLaneSmootherV3.reset()
        hudInterp.reset()
        hudSmoother.reset()
        simActive = false
        simSpeedMps = null
        // addendum_80d: a new run starts without the speed, time and acceleration of the last one
        kf = newSpeedFilter()
        forward = ForwardAccel()
        lastTNs = null
        lastGpsTNs = null
        lastA = 0.0
        lastSpeedSource = null
        vtVoter?.reset()
        lastMarking = null
        lastMarkMs = 0.0
        laneProduceCount = 0L
        cachedArgb = null
        laneEventEngine?.reset()
    }

    private fun pixelsOf(bitmap: Bitmap): IntArray {
        val n = bitmap.width * bitmap.height
        val buf = cachedArgb
        val argb = if (buf != null && buf.size == n && cachedArgbW == bitmap.width && cachedArgbH == bitmap.height) {
            buf
        } else {
            IntArray(n).also {
                cachedArgb = it
                cachedArgbW = bitmap.width
                cachedArgbH = bitmap.height
            }
        }
        bitmap.getPixels(argb, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        return argb
    }

    companion object {
        /** ed_phone_marking_20261003/marking_c16_ensemble.onnx sha256. */
        const val MARKING_SHA256 = "eecaadc6d4343e3b84df5c5561fce765ed1e12a2de4886235c1b3a994c2999cf"
        const val MARKING_ASSET = "models/marking_c16_ensemble.onnx"
        /** [recentHoldLead] entry for a frame without a LeadHold lead */
        private const val NO_LEAD = Int.MIN_VALUE
    }
}
