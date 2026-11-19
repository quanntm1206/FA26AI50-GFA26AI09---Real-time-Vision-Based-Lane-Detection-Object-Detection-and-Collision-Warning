package com.fa26ai71.adas.proto.depth

import kotlin.math.roundToLong

/** Per-track output of one frame: rangeM = reported distance (near face minus bumper), V2-M for the TTC gate, TTC + level. */
data class DepthTrack(
    val trackId: Int,
    val rangeM: Double?,
    val v2mM: Double?,
    val fucStatus: String?,
    val ttcS: Double?,
    val level: Int,
)

/**
 * Range + TTC of the tracks of one frame for a non-app RunConfig (range v2m / fuc, ttc ls5 / ekf_h). The app variants are not
 * computed here (AdasPipeline keeps RangeSizePrior / TtcEstimator for them). TTC time = video time when replaying (KITTI frames
 * are exactly 1/fps apart), else the frame clock; frame index = rint(t * fps) as the reference RangeTTC uses frame / fps.
 */
class DepthTtcStage(
    private val params: DepthTtcParams,
    val rangeMode: String,
    val ttcMode: String,
    private val fyOverride: Double?,
    private val cyOverride: Double?,
    private val camHOverride: Double?,
    private val bumperM: Double,
) {
    private val v2m = RangeV2M(params)
    private val fuc = if (rangeMode == "fuc") RangeFuc(params) else null
    private val ttc: TtcFilter? = when (ttcMode) {
        "ls5" -> TtcLs5(params.ttc)
        "ekf_h" -> TtcEkfH(params.ttc)
        else -> null
    }

    fun reset() { fuc?.reset(); ttc?.reset() }

    fun frameIndex(tS: Double): Int = Math.rint(tS * params.ttc.fps).roundToLong().toInt()

    /** objects: tracked boxes of the frame (any class; classes without a prior get null range / no TTC). */
    fun apply(objects: List<RangeInput>, imgW: Int, imgH: Int, appFy: Double, tS: Double): List<DepthTrack> {
        val cam = CamIntrinsics(fyOverride ?: appFy, cyOverride ?: imgH / 2.0, imgH, camHOverride ?: A73_CAM_H_M)
        val zv = v2m.estimate(objects, cam)
        val zr = when (rangeMode) {
            "fuc" -> fuc!!.estimate(objects, cam)
            else -> zv
        }
        val ranged = objects.indices.filter { zv[it].rangeM != null }
        val tt = ttc?.update(frameIndex(tS), ranged.map { i ->
            val o = objects[i]
            TtcInput(o.trackId, o.cls, o.x1, o.y1, o.x2, o.y2, zv[i].rangeM!!)
        })
        val ttByIdx = ranged.withIndex().associate { (k, i) -> i to tt?.get(k) }
        return objects.indices.map { i ->
            val r = ttByIdx[i]
            DepthTrack(
                objects[i].trackId,
                if (rangeMode == "app") null else zr[i].rangeM?.let { it - bumperM },
                zv[i].rangeM,
                zr[i].fucStatus,
                r?.ttcS,
                r?.level ?: 0,
            )
        }
    }

    companion object {
        /** A73 camera height when no cam_h extra is given: the camera-profile estimate (qualitative, phone not calibrated). */
        const val A73_CAM_H_M = 1.5
    }
}
