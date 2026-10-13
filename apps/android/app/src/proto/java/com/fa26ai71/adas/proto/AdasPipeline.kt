package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.Rect
import com.fa26ai71.adas.inference.UfldLaneRuntime
import java.util.ArrayDeque

data class PipelineOutput(
    val tracks: List<Track>,
    val lead: Track?,
    val lanes: List<List<Pair<Float, Float>>>,
    val ego: LaneBoundary?,
    val assessment: SafeGapAssessment,
    val speedMps: Double?,
    val ttcS: Double?,
    val detMs: Double,
    val laneMs: Double,
    val totalMs: Double,
)

class AdasPipeline(
    private val yolo: YoloDetector,
    private val laneRuntime: UfldLaneRuntime?,
    private val sizePrior: RangeSizePrior,
    private val safeGap: SafeGapRule,
    private val bumperOffsetM: Double,
    private val fyOverride: Double?,
    private val yHorizonFrac: Float,
    private var adverse: Boolean,
) {
    private val tracker = SimpleTracker()
    private val kf = SpeedKalman(qAcc = 0.05, qBias = 0.005, rGps = 0.04)
    private val forward = ForwardAccel()
    private val rangeHist = ArrayDeque<RangeSample>()
    private var frameIndex = 0L
    private var lastState: String? = null
    private var lastTNs: Long? = null
    private var lastA = 0.0
    private var accelSamples = 0

    fun setAdverse(v: Boolean) { adverse = v }

    fun onGps(speedMps: Double, speedAcc: Double?, tNs: Long) {
        val r = maxOf(speedAcc ?: 0.05, 0.05)
        val rVar = r * r
        val prev = lastTNs
        if (prev != null && kf.speed() != null) {
            val dt = (tNs - prev) / 1e9
            if (dt > 0) kf.predict(lastA, dt)
        }
        kf.update(speedMps, rVar)
        lastTNs = tNs
    }

    fun onAccel(x: Float, y: Float, z: Float, tNs: Long) {
        forward.add(x, y, z)
        accelSamples++
        val a = forward.project(x, y, z)
        if (a != null) {
            val prev = lastTNs
            if (prev != null && kf.speed() != null) {
                val dt = (tNs - prev) / 1e9
                if (dt > 0) kf.predict(a.toDouble(), dt)
            }
            lastA = a.toDouble()
            lastTNs = tNs
        }
    }

    fun setSimSpeed(kmh: Double, tNs: Long) {
        onGps(kmh / 3.6, 0.0, tNs)
    }

    fun process(
        bitmap: Bitmap,
        tNs: Long,
        runLane: Boolean,
    ): PipelineOutput {
        val t0 = System.nanoTime()
        val det = yolo.detect(bitmap)
        val fy = RangeSizePrior.fyForFrameWidth(bitmap.width, fyOverride)
        val ranged = det.boxes.map { box ->
            val est = sizePrior.estimate(box.className, box.h.toDouble(), fy, bumperOffsetM)
            box to est
        }
        val tracks = tracker.update(ranged.map { it.first }).map { tr ->
            val est = ranged.firstOrNull { it.first === tr.box ||
                (it.first.classId == tr.box.classId &&
                    kotlin.math.abs(it.first.cx - tr.box.cx) < 1f) }?.second
            if (est != null) tr.copy(rangeM = est.rangeM, rangeSigmaM = est.sigmaM) else tr
        }
        // re-update tracker store ranges by rebuilding list only for output
        var laneMs = 0.0
        var lanes: List<List<Pair<Float, Float>>> = emptyList()
        if (runLane && laneRuntime != null) {
            val lt0 = System.nanoTime()
            val res = laneRuntime.run(bitmap, Rect(0, 0, bitmap.width, bitmap.height), 0)
            laneMs = (System.nanoTime() - lt0) / 1e6
            lanes = res.lanes.map { ln -> ln.map { p -> p.x.toFloat() to p.y.toFloat() } }
        }
        val ego = LeadSelector.egoLaneFromUfld(lanes, bitmap.width, bitmap.height)
        val lead = LeadSelector.select(tracks, ego, bitmap.width, bitmap.height, yHorizonFrac)
        if (lead?.rangeM != null) {
            rangeHist.addLast(RangeSample(tNs, lead.rangeM))
            while (rangeHist.size > 120) rangeHist.removeFirst()
        }
        val speed = if (accelSamples < 200) {
            // GPS-only until axis ready / enough samples — still use kf if updated
            kf.speed()
        } else kf.speed()
        val speedSigma = kf.p00()?.let { kotlin.math.sqrt(it.coerceAtLeast(0.0)) }
        val assess = safeGap.assess(
            rangeM = lead?.rangeM,
            rangeSigmaM = lead?.rangeSigmaM,
            speedMps = speed,
            speedSigmaMps = speedSigma,
            adverse = adverse,
            k = 0.0,
        )
        val ttc = TtcEstimator.ttc(rangeHist.toList(), tNs)
        frameIndex++
        val totalMs = (System.nanoTime() - t0) / 1e6
        return PipelineOutput(tracks, lead, lanes, ego, assess, speed, ttc, det.inferMs, laneMs, totalMs)
    }

    fun clear() { tracker.clear(); rangeHist.clear() }
}
