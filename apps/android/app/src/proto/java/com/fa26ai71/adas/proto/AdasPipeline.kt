package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import com.fa26ai71.adas.inference.UfldLaneRuntime
import com.fa26ai71.adas.marking.ClrnetLaneRuntime
import com.fa26ai71.adas.teach.CropSpec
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
)

class AdasPipeline(
    private val yolo: YoloDetector?,
    private var ufldRuntime: UfldLaneRuntime?,
    private var clrnetRuntime: ClrnetLaneRuntime?,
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
) {
    private val tracker = SimpleTracker()
    private val leadHold = LeadHold()
    private val kf = SpeedKalman(qAcc = 0.05, qBias = 0.005, rGps = 0.04)
    private val forward = ForwardAccel()
    private val rangeHist = ArrayDeque<RangeSample>()
    private var frameIndex = 0L
    private var lastTNs: Long? = null
    private var lastA = 0.0
    private var accelSamples = 0
    private var lastSpeedSource: String? = null
    private var activeLaneModel: String = "none"
    private var lastLanes: List<List<Pair<Float, Float>>> = emptyList()

    fun setAdverse(v: Boolean) { adverse = v }
    fun setCropTopFraction(v: Double) { cropTopFraction = v.coerceIn(0.0, 0.6) }
    fun setPreferClrnet(v: Boolean) { preferClrnet = v }
    fun setDemoSpeed(enabled: Boolean, kmh: Double) {
        demoSpeedEnabled = enabled
        demoSpeedKmh = kmh.coerceIn(0.0, 130.0)
    }
    fun setLaneRuntimes(ufld: UfldLaneRuntime?, clrnet: ClrnetLaneRuntime?) {
        ufldRuntime = ufld
        clrnetRuntime = clrnet
    }
    fun activeLaneModel(): String = activeLaneModel
    fun fusedSpeedMps(): Double? = kf.speed()
    fun fusedSpeedSource(): String? = lastSpeedSource

    fun onGps(speedMps: Double, speedAcc: Double?, tNs: Long, source: String = "GPS") {
        if (demoSpeedEnabled) return
        val r = maxOf(speedAcc ?: 0.05, 0.05)
        val rVar = r * r
        val prev = lastTNs
        if (prev != null && kf.speed() != null) {
            val dt = (tNs - prev) / 1e9
            if (dt > 0) kf.predict(lastA, dt)
        }
        kf.update(speedMps, rVar)
        lastTNs = tNs
        lastSpeedSource = source
    }

    fun onAccel(x: Float, y: Float, z: Float, tNs: Long) {
        if (demoSpeedEnabled) return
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
        val rVar = 0.0001
        val prev = lastTNs
        if (prev != null && kf.speed() != null) {
            val dt = (tNs - prev) / 1e9
            if (dt > 0) kf.predict(0.0, dt)
        }
        kf.update(kmh / 3.6, rVar)
        lastTNs = tNs
        lastSpeedSource = "SIM"
    }

    fun process(
        bitmap: Bitmap,
        tNs: Long,
        runLane: Boolean,
    ): PipelineOutput {
        if (demoSpeedEnabled) {
            setSimSpeed(demoSpeedKmh, tNs)
        }
        val t0 = System.nanoTime()
        val det = yolo?.detect(bitmap)
            ?: YoloResult(emptyList(), 0.0, LetterboxMeta(320, 1f, 0f, 0f, bitmap.width, bitmap.height))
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
        var laneMs = 0.0
        var lanes: List<List<Pair<Float, Float>>> = emptyList()
        if (runLane) {
            val crop = CropSpec(bitmap.width, bitmap.height, cropTopFraction)
            val rect = Rect(0, crop.top, bitmap.width, crop.bottom)
            val useClr = preferClrnet && clrnetRuntime != null
            val lt0 = System.nanoTime()
            if (useClr) {
                activeLaneModel = "CLRNet"
                lanes = clrnetRuntime!!.run(bitmap, rect).map { ln ->
                    ln.map { p -> p.x.toFloat() to p.y.toFloat() }
                }
            } else if (ufldRuntime != null) {
                activeLaneModel = "UFLD"
                val res = ufldRuntime!!.run(bitmap, rect, 0)
                lanes = res.lanes.map { ln -> ln.map { p -> p.x.toFloat() to p.y.toFloat() } }
            } else if (clrnetRuntime != null) {
                activeLaneModel = "CLRNet"
                lanes = clrnetRuntime!!.run(bitmap, rect).map { ln ->
                    ln.map { p -> p.x.toFloat() to p.y.toFloat() }
                }
            } else {
                activeLaneModel = "none"
            }
            laneMs = (System.nanoTime() - lt0) / 1e6
            lastLanes = lanes
            if (frameIndex < 3L) {
                Log.i(
                    "AdasProto",
                    "lane model=$activeLaneModel cropTop=${crop.top} cropH=${crop.cropHeight} nLanes=${lanes.size}",
                )
            }
        } else {
            lanes = lastLanes
        }
        val ego = LeadSelector.egoLaneFromUfld(lanes, bitmap.width, bitmap.height)
        val selected = LeadSelector.select(tracks, ego, bitmap.width, bitmap.height, yHorizonFrac)
        val hold = leadHold.update(selected, tracks, tNs, ego)
        val lead = hold.lead
        if (lead?.rangeM != null) {
            rangeHist.addLast(RangeSample(tNs, lead.rangeM))
            while (rangeHist.size > 120) rangeHist.removeFirst()
        }
        val speed = kf.speed()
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
        val src = when {
            speed == null -> null
            demoSpeedEnabled || lastSpeedSource == "SIM" -> "SIM"
            else -> lastSpeedSource ?: "GPS"
        }
        return PipelineOutput(
            tracks, lead, hold.isHeld, lanes, ego, assess, speed, src, ttc,
            det.inferMs, laneMs, totalMs, activeLaneModel,
        )
    }

    fun clear() {
        tracker.clear()
        leadHold.reset()
        rangeHist.clear()
        lastLanes = emptyList()
    }
}
