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
    /** D5 parameters (assets/d5_v13.json), required when rangeMode == "d5". */
    d5: D5Params? = null,
) {
    private val v2m = RangeV2M(params)
    private val fuc = if (rangeMode == "fuc") RangeFuc(params) else null
    private val rangeD5: RangeD5? = if (rangeMode == "d5") RangeD5(requireNotNull(d5) { "rangeMode d5 needs D5Params" }) else null
    private val ttc: TtcFilter? = when (ttcMode) {
        "ls5" -> TtcLs5(params.ttc)
        "ekf_h" -> TtcEkfH(params.ttc)
        else -> null
    }

    fun reset() { fuc?.reset(); rangeD5?.reset(); ttc?.reset() }

    /**
     * D5 depth of the objects with a prior class (null for the others): one RangeD5.estimate per frame, then prune of the tracks not
     * seen for 1 s. rangeM = z5 (NaN or <= 0 -> null); fucStatus = d5 once the ladder offsets are calibrated, d5_warmup before.
     */
    private fun estimateD5(r: RangeD5, objects: List<RangeInput>, imgW: Int, imgH: Int, fy: Double, cy: Double, tS: Double): List<RangeResult> {
        val idx = objects.indices.filter { D5_PRIOR_CLASS.containsKey(objects[it].cls) }
        val cam = D5Cam(fy, fy, imgW / 2.0, cy, imgW.toDouble(), imgH.toDouble())
        val z = r.estimate(tS, idx.map { i ->
            val o = objects[i]
            D5Object(o.trackId, D5_PRIOR_CLASS.getValue(o.cls), o.x1, o.y1, o.x2, o.y2)
        }, cam)
        r.prune(tS, 1.0)
        val status = if (r.calibrated) "d5" else "d5_warmup"
        val byIdx = idx.withIndex().associate { (k, i) -> i to z[k] }
        return objects.indices.map { i ->
            val z5 = byIdx[i]
            RangeResult(if (z5 != null && z5.isFinite() && z5 > 0.0) z5 else null, status)
        }
    }

    fun frameIndex(tS: Double): Int = Math.rint(tS * params.ttc.fps).roundToLong().toInt()

    /** objects: tracked boxes of the frame (any class; classes without a prior get null range / no TTC). */
    fun apply(objects: List<RangeInput>, imgW: Int, imgH: Int, appFy: Double, tS: Double): List<DepthTrack> {
        val cam = CamIntrinsics(fyOverride ?: appFy, cyOverride ?: imgH / 2.0, imgH, camHOverride ?: A73_CAM_H_M)
        val zv = v2m.estimate(objects, cam)
        val zr = when (rangeMode) {
            "fuc" -> fuc!!.estimate(objects, cam)
            "d5" -> estimateD5(rangeD5!!, objects, imgW, imgH, cam.fy, cam.cy, tS)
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

        /** App detector class -> KITTI prior class of D5 (other classes get no D5 range). */
        val D5_PRIOR_CLASS: Map<String, String> = mapOf(
            "car" to "Car", "truck" to "Truck", "bus" to "Truck", "pedestrian" to "Pedestrian",
            "rider" to "Cyclist", "motorcycle" to "Cyclist", "bicycle" to "Cyclist",
        )
    }
}
